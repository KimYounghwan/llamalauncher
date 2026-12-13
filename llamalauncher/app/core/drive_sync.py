"""구글 드라이브(데스크톱 앱이 만든 동기화 폴더)로 모델을 저장하고 다시 가져온다.

라마런처는 드라이브에 직접 로그인하지 않는다. 드라이브 앱의 폴더에 복사하면 드라이브 앱이 올리고,
그 폴더에서 복사해 오면 드라이브 앱이 받아 준다. 그래서 어떤 폴더(외장 디스크, NAS 등)에도 그대로 쓸 수 있다.

드라이브 폴더 구조:
    <폴더>/<owner>/<repo>/<모델 파일들>          허깅페이스에서 받은 모델
    <폴더>/내 모델/<이름>/<모델 파일들>          저장소를 모르는 모델
    <같은 폴더>/<본 파일 이름>.llamalauncher.json  저장 정보(저장소, 양자화, 파일별 크기·SHA-256)

드라이브 앱의 '스트리밍' 모드에서는 파일 내용을 읽는 순간 받기 시작하므로,
목록을 만들 때는 파일 내용을 읽지 않는다(크기·날짜와 저장 정보 파일만 본다).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import gguf
from . import model_library as lib
from .downloader import free_space, manifest_path, read_manifest

META_SUFFIX = ".llamalauncher.json"
DEFAULT_SUBDIR = "LlamaLauncher 모델"
NO_REPO_DIR = "내 모델"
CHUNK = 8 * 1024 * 1024
DRIVE_DOWNLOAD_URL = "https://www.google.com/drive/download/"
MY_DRIVE_NAMES = ("My Drive", "내 드라이브")

# 드라이브로 보낼 수 없는 모델 (다른 앱이 자기 방식으로 관리)
UNSUPPORTED = {lib.Source.OLLAMA: "Ollama 모델은 Ollama가 자기 방식으로 관리해서 보낼 수 없어요.",
               lib.Source.STRATA: "Strata 모델은 Strata가 관리해서 보낼 수 없어요."}

Progress = Callable[[int, int, str], None]   # (복사한 바이트, 전체 바이트, 지금 파일 이름)


class Cancelled(Exception):
    pass


class DriveError(Exception):
    pass


# ---------------------------------------------------------------- 드라이브 폴더 찾기
def find_drive_roots(home: Optional[Path] = None, platform: str = sys.platform) -> list[Path]:
    """구글 드라이브 데스크톱 앱의 '내 드라이브' 폴더들 (계정마다 하나)."""
    home = Path(home or Path.home())
    found: list[Path] = []

    def add_my_drive(base: Path) -> None:
        for n in MY_DRIVE_NAMES:
            p = base / n
            if p.is_dir() and p not in found:
                found.append(p)

    if platform == "darwin":
        cloud = home / "Library" / "CloudStorage"
        if cloud.is_dir():
            for d in sorted(cloud.glob("GoogleDrive-*")):
                add_my_drive(d)
        add_my_drive(Path("/Volumes/GoogleDrive"))   # 예전 드라이브 앱
    elif platform == "win32":
        for letter in "GHIJKLMNOPQRSTUVWXYZDEF":
            add_my_drive(Path(f"{letter}:/"))
        add_my_drive(home)                           # 미러링 모드: C:\Users\<이름>\My Drive
    for legacy in (home / "Google Drive", home / "GoogleDrive"):
        if legacy.is_dir() and legacy not in found:
            found.append(legacy)
    return found


def default_folder(home: Optional[Path] = None, platform: str = sys.platform) -> Optional[Path]:
    roots = find_drive_roots(home, platform)
    return roots[0] / DEFAULT_SUBDIR if roots else None


def resolve_folder(setting: str, home: Optional[Path] = None, platform: str = sys.platform) -> Optional[Path]:
    """설정에 고른 폴더가 있으면 그것, 없으면 찾은 드라이브 안의 기본 폴더."""
    if setting:
        return Path(setting).expanduser()
    return default_folder(home, platform)


def is_cloud_path(p: Path, home: Optional[Path] = None) -> bool:
    """드라이브 앱 폴더 안인지 (안내 문구용)."""
    s = str(p)
    return any(s.startswith(str(r)) for r in find_drive_roots(home)) or "CloudStorage" in s


# ---------------------------------------------------------------- 저장 정보
@dataclass
class DriveFile:
    rel: str            # 모델 폴더 기준 상대 경로 (폴더형 모델은 '<폴더>/<파일>')
    size: int
    sha256: str = ""


@dataclass
class DriveModel:
    base: Path                      # 모델 파일이 있는 폴더
    main: str                       # 본 파일(또는 폴더) 이름
    name: str = ""
    repo: str = ""
    quant: str = ""
    fmt: str = "gguf"
    mmproj: str = ""
    files: list[DriveFile] = field(default_factory=list)
    saved_at: Optional[datetime] = None
    meta_path: Optional[Path] = None   # 없으면 라마런처가 저장하지 않은(직접 넣은) 파일

    @property
    def main_path(self) -> Path:
        return self.base / self.main

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def display_name(self) -> str:
        if self.name:
            return self.name
        stem = gguf.SPLIT_RE.sub("", self.main)
        return stem[:-5] if stem.lower().endswith(".gguf") else stem

    def missing(self) -> list[str]:
        """저장 정보에는 있는데 아직 폴더에 안 보이는 파일 (다른 컴퓨터에서 올리는 중 등)."""
        return [f.rel for f in self.files if not (self.base / f.rel).exists()]


def meta_path_for(base: Path, main: str) -> Path:
    return base / (main + META_SUFFIX)


def read_meta(p: Path) -> Optional[DriveModel]:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(d, dict) or not d.get("main"):
        return None
    files = [DriveFile(rel=str(f.get("path", "")), size=int(f.get("size") or 0), sha256=str(f.get("sha256") or ""))
             for f in d.get("files") or [] if isinstance(f, dict) and f.get("path")]
    saved = None
    try:
        saved = datetime.fromisoformat(d["saved_at"]) if d.get("saved_at") else None
    except (ValueError, TypeError):
        pass
    return DriveModel(base=p.parent, main=str(d["main"]), name=str(d.get("name") or ""), repo=str(d.get("repo") or ""),
                      quant=str(d.get("quant") or ""), fmt=str(d.get("format") or "gguf"),
                      mmproj=str(d.get("mmproj") or ""), files=files, saved_at=saved, meta_path=p)


def write_meta(dm: DriveModel) -> Path:
    p = meta_path_for(dm.base, dm.main)
    data = {"app": "LlamaLauncher", "version": 1, "name": dm.name, "repo": dm.repo, "quant": dm.quant,
            "format": dm.fmt, "main": dm.main, "mmproj": dm.mmproj or None,
            "files": [{"path": f.rel, "size": f.size, "sha256": f.sha256} for f in dm.files],
            "saved_at": datetime.now().isoformat(timespec="seconds")}
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    dm.meta_path = p
    return p


# ---------------------------------------------------------------- 드라이브 목록
def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def list_models(folder: Path) -> list[DriveModel]:
    """드라이브 폴더의 모델. 저장 정보가 있는 모델 + 사용자가 직접 넣은 .gguf 파일."""
    folder = Path(folder)
    out: list[DriveModel] = []
    if not folder.is_dir():
        return out
    covered: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [x for x in dirnames if not x.startswith(".")]
        for fn in filenames:
            if fn.endswith(META_SUFFIX):
                dm = read_meta(Path(dirpath) / fn)
                if dm:
                    out.append(dm)
                    covered |= {(dm.base / f.rel) for f in dm.files} | {dm.main_path}
    for p in lib.scan_folder(folder):
        if p in covered:
            continue
        parts = [q for q in gguf.split_parts(p) if q.exists()]
        mm = next((q for q in sorted(p.parent.glob("*.gguf")) if "mmproj" in q.name.lower()), None)
        files = [DriveFile(rel=q.name, size=_size(q)) for q in parts]
        if mm:
            files.append(DriveFile(rel=mm.name, size=_size(mm)))
        rel = p.relative_to(folder).parts
        repo = f"{rel[0]}/{rel[1]}" if len(rel) >= 3 and rel[0] != NO_REPO_DIR else ""
        try:
            saved = datetime.fromtimestamp(p.stat().st_mtime)
        except OSError:
            saved = None
        out.append(DriveModel(base=p.parent, main=p.name, repo=repo, quant=lib.quant_from_name(p.name),
                              mmproj=mm.name if mm else "", files=files, saved_at=saved))
    out.sort(key=lambda d: d.display_name.lower())
    return out


def find_saved(m: lib.LocalModel, folder: Path) -> Optional[DriveModel]:
    """이 모델이 이미 드라이브 폴더에 저장돼 있으면 그 정보."""
    p = meta_path_for(_dest_dir(m, folder), m.path.name)
    return read_meta(p) if p.is_file() else None


# ---------------------------------------------------------------- 복사
def _copy(src: Path, dst: Path, done: int, total: int, progress: Optional[Progress],
          cancelled: Callable[[], bool]) -> tuple[str, int]:
    """src → dst.part → dst. 읽으면서 SHA-256을 계산한다. (해시, 누적 바이트)"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    h = hashlib.sha256()
    try:
        with open(src, "rb") as fi, open(part, "wb") as fo:
            while True:
                if cancelled():
                    raise Cancelled()
                buf = fi.read(CHUNK)
                if not buf:
                    break
                fo.write(buf)
                h.update(buf)
                done += len(buf)
                if progress:
                    progress(done, total, dst.name)
        os.replace(part, dst)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    try:
        shutil.copystat(src, dst)
    except OSError:
        pass
    return h.hexdigest(), done


def _hash(p: Path, done: int, total: int, progress: Optional[Progress], cancelled: Callable[[], bool],
          label: str) -> tuple[str, int]:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            if cancelled():
                raise Cancelled()
            buf = f.read(CHUNK)
            if not buf:
                break
            h.update(buf)
            done += len(buf)
            if progress:
                progress(done, total, label)
    return h.hexdigest(), done


def _safe(name: str) -> str:
    bad = '<>:"/\\|?*'
    s = "".join("_" if c in bad or ord(c) < 32 else c for c in name).strip(" .")
    return s or "model"


def _dest_dir(m: lib.LocalModel, folder: Path) -> Path:
    if m.repo and "/" in m.repo:
        owner, name = m.repo.split("/", 1)
        return Path(folder) / _safe(owner) / _safe(name)
    return Path(folder) / NO_REPO_DIR / _safe(m.display_name)


def local_files(m: lib.LocalModel) -> list[tuple[Path, str]]:
    """드라이브로 보낼 (원본 경로, 드라이브 쪽 상대 경로). 분할 조각·비전 파일 포함, 폴더형은 폴더 안 파일 전부."""
    if m.source in UNSUPPORTED:
        raise DriveError(UNSUPPORTED[m.source])
    if m.path.is_dir():
        out = []
        for p in sorted(m.path.rglob("*")):
            if p.is_file() and not any(x.startswith(".") for x in p.relative_to(m.path).parts):
                out.append((p, f"{m.path.name}/{p.relative_to(m.path).as_posix()}"))
        return out
    out = [(p, p.name) for p in gguf.split_parts(m.path)]
    missing = [p.name for p, _ in out if not p.is_file()]
    if missing:
        raise DriveError(f"분할 조각이 빠져 있어요: {', '.join(missing)}")
    if m.mmproj and m.mmproj.is_file():
        out.append((m.mmproj, m.mmproj.name))
    return out


def export_model(m: lib.LocalModel, folder: Path, progress: Optional[Progress] = None,
                 cancelled: Callable[[], bool] = lambda: False, name: str = "") -> DriveModel:
    """모델을 드라이브 폴더로 복사하고 저장 정보를 남긴다. 원본은 건드리지 않는다.
    이미 같은 파일(크기·SHA-256 일치)이 있으면 다시 복사하지 않는다."""
    folder = Path(folder)
    files = local_files(m)
    total = sum(_size(p) for p, _ in files)
    dest = _dest_dir(m, folder)
    old = find_saved(m, folder)
    old_sha = {f.rel: (f.size, f.sha256) for f in old.files} if old else {}
    need = sum(_size(p) for p, rel in files if _size(dest / rel) != _size(p) or rel not in old_sha)
    if need and free_space(folder) < need:
        raise DriveError(f"드라이브 폴더 쪽 공간이 부족해요. 필요: {need / 1e9:.1f}GB, "
                         f"남은 공간: {free_space(folder) / 1e9:.1f}GB")
    done = 0
    out: list[DriveFile] = []
    copied: list[Path] = []
    try:
        for src, rel in files:
            dst = dest / rel
            size = _size(src)
            prev = old_sha.get(rel)
            if prev and dst.is_file() and _size(dst) == size == prev[0] and prev[1]:
                sha, done = _hash(src, done, total, progress, cancelled, f"{src.name} (이미 있음, 확인 중)")
                if sha == prev[1]:
                    out.append(DriveFile(rel, size, sha))
                    continue
                done -= size
            existed = dst.exists()
            sha, done = _copy(src, dst, done, total, progress, cancelled)
            if not existed:
                copied.append(dst)
            out.append(DriveFile(rel, size, sha))
    except BaseException:
        if not old:   # 처음 저장하다 멈췄으면, 반쯤 저장된 모델을 남기지 않는다
            for p in copied:
                p.unlink(missing_ok=True)
        raise
    dm = DriveModel(base=dest, main=m.path.name, name=name, repo=m.repo, quant=m.quant, fmt=m.fmt,
                    mmproj=m.mmproj.name if (m.mmproj and not m.path.is_dir()) else "", files=out)
    write_meta(dm)
    return dm


def import_dest(dm: DriveModel, models_dir: Path) -> Path:
    """가져올 곳: 받은 모델과 같은 구조 (<models>/<owner>/<repo>, 폴더형은 <models>/<형식>/<폴더 이름>)."""
    models_dir = Path(models_dir)
    if dm.fmt != "gguf":
        return models_dir / _safe(dm.fmt)   # 파일 경로가 '<폴더 이름>/...'이라 폴더째 들어간다
    if dm.repo and "/" in dm.repo:
        owner, name = dm.repo.split("/", 1)
        return models_dir / _safe(owner) / _safe(name)
    return models_dir / "drive" / _safe(dm.display_name)


def local_copy(dm: DriveModel, models_dir: Path) -> Optional[Path]:
    """이미 내 모델 폴더에 있으면 그 본 파일 경로."""
    dest = import_dest(dm, models_dir)
    p = dest / dm.main
    if not p.exists():
        return None
    for f in dm.files:
        if _size(dest / f.rel) != f.size and not (dest / f.rel).is_dir():
            return None
    return p


def import_model(dm: DriveModel, models_dir: Path, progress: Optional[Progress] = None,
                 cancelled: Callable[[], bool] = lambda: False) -> Path:
    """드라이브 폴더의 모델을 내 모델 폴더로 복사하고 SHA-256으로 검사한다. 드라이브 쪽 파일은 그대로 둔다."""
    missing = dm.missing()
    if missing:
        raise DriveError("드라이브에 아직 없는 파일이 있어요 (드라이브 앱이 받는 중일 수 있어요):\n" + "\n".join(missing))
    models_dir = Path(models_dir)
    dest = import_dest(dm, models_dir)
    total = dm.size
    need = sum(f.size for f in dm.files if _size(dest / f.rel) != f.size)
    if need and free_space(models_dir) < need + 1_000_000_000:
        raise DriveError(f"이 컴퓨터의 공간이 부족해요. 필요: {need / 1e9:.1f}GB, "
                         f"남은 공간: {free_space(models_dir) / 1e9:.1f}GB")
    done = 0
    copied: list[Path] = []
    try:
        for f in dm.files:
            src, dst = dm.base / f.rel, dest / f.rel
            if dst.is_file() and _size(dst) == f.size:
                if f.sha256:
                    sha, done = _hash(dst, done, total, progress, cancelled, f"{dst.name} (이미 있음, 확인 중)")
                    if sha == f.sha256:
                        continue
                    done -= f.size
                else:
                    done += f.size
                    continue
            sha, done = _copy(src, dst, done, total, progress, cancelled)
            copied.append(dst)
            if f.sha256 and sha != f.sha256:
                raise DriveError(f"{f.rel}: 내용이 저장할 때와 달라요 (SHA-256 불일치). "
                                 "드라이브 앱이 아직 다 받지 못했거나 파일이 손상됐을 수 있어요.")
    except DriveError:
        for p in copied:
            p.unlink(missing_ok=True)
        raise
    main = dest / dm.main
    _add_manifest(models_dir, dm, main, dest)
    return main


def _add_manifest(models_dir: Path, dm: DriveModel, main: Path, dest: Path) -> None:
    """가져온 모델도 받은 모델처럼 '내 모델'에 저장소 정보와 함께 보이게 한다."""
    entries = [e for e in read_manifest(models_dir) if e.get("path") != str(main)]
    entries.append({"path": str(main), "repo": dm.repo, "quant": dm.quant, "size": dm.size,
                    "files": [f.rel for f in dm.files], "format": dm.fmt,
                    "mmproj": str(dest / dm.mmproj) if dm.mmproj else None,
                    "downloaded_at": datetime.now().isoformat(timespec="seconds"), "from": "drive"})
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        manifest_path(models_dir).write_text(json.dumps({"models": entries}, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    except OSError:
        pass


def total_size(models: Iterable[DriveModel]) -> int:
    return sum(d.size for d in models)
