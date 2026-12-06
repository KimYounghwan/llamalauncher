"""Strata: 큰 모델을 일반 PC·Mac에서 돌리는 추론 엔진 (NVIDIA·AMD·Intel·Apple Silicon). https://github.com/Niko1221/Strata

라마런처는 '엔진 연결'만 한다.
- 설치: 공식 설치 스크립트(install.sh / install.ps1)로 `strata` 터미널 도구를 설치한다 (~/.local/share/strata, ~/.local/bin/strata).
- 모델: 받기·준비(전용 팩, 전문가 테이블, 초안 레이어 등)는 Strata 앱이나 `strata launch`가 한다. 준비가 끝나면 설치 폴더에
  실행 설정 `strata-<모델>.json`이 생기고, 라마런처는 그 파일을 [내 모델]·[서버] 목록에 보여 준다.
- 실행: `strata serve --profile <설정 파일> --host --port` (포그라운드 서버 — 라마런처가 멈추면 엔진도 같이 멈춘다).
  API 키는 STRATA_API_KEY 환경 변수로 넘긴다. /health는 모델이 다 올라온 뒤에만 응답한다.
- API: OpenAI 호환 /v1, Anthropic /v1/messages (Claude Code 바로 연결 가능).
"""

from __future__ import annotations

import os
import platform
import re
import sys
from pathlib import Path
from typing import Optional

from .base import (
    CommandStep, InstallPlan, Launcher, LauncherStatus, OpenUrlStep, RemovePathStep, ServeSpec, run_capture, which,
)

REPO = "Niko1221/Strata"
RELEASES = f"https://github.com/{REPO}/releases/latest"
INSTALL_SH = f"{RELEASES}/download/install.sh"
INSTALL_PS1 = f"{RELEASES}/download/install.ps1"
VERSION_RE = re.compile(r"strata\s+(\d+(?:\.\d+)+[\w.\-]*)")


def strata_data_dir() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Strata"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "strata"


def strata_bin_dir() -> Path:
    return Path(os.environ.get("STRATA_BIN_DIR") or Path.home() / ".local" / "bin")


def install_command(platform_name: str = sys.platform) -> list[str]:
    """공식 설치 스크립트를 임시 파일로 받아 실행한다 (관리자 권한 필요 없음, 홈 폴더 안에만 설치)."""
    if platform_name == "win32":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                f"irm -TimeoutSec 120 {INSTALL_PS1} | iex"]
    script = ('f="$(mktemp "${TMPDIR:-/tmp}/strata-install.XXXXXX")" || exit 1; '
              f'curl -fsSL --connect-timeout 15 --max-time 120 {INSTALL_SH} -o "$f" && sh "$f"; '
              'r=$?; rm -f "$f"; exit $r')
    return ["/bin/sh", "-c", script]


class StrataLauncher(Launcher):
    id = "strata"
    name = "Strata"
    description = ("큰 모델(30B~125B급 MoE)을 일반 PC·Mac에서 돌리는 엔진. Claude Code가 쓰는 API도 바로 지원해요. "
                   "모델 받기·준비는 Strata 앱이나 'strata launch'로 하고, 라마런처는 준비된 모델을 실행·연결해요.")
    homepage = f"https://github.com/{REPO}"
    formats = ("strata",)
    default_port = 8080
    model_is_config = True
    web_ui = True    # http://<주소>/ 채팅 화면

    def availability(self, system):
        mach = platform.machine().lower()
        if sys.platform == "darwin" and mach not in ("arm64", "aarch64"):
            return False, "Mac은 Apple Silicon(M1 이후)만 지원해요."
        if sys.platform == "darwin":
            try:
                major = int(platform.mac_ver()[0].split(".")[0])
            except (ValueError, IndexError):
                major = 0
            if major and major < 15:
                return False, f"macOS 15 이상이 필요해요 (지금 {platform.mac_ver()[0]})."
        return True, ""

    def _candidates(self) -> list[Path]:
        exe = "strata.cmd" if sys.platform == "win32" else "strata"
        cands = [which("strata"), strata_bin_dir() / exe, strata_data_dir() / "terminal" / "current" / "bin" / exe]
        if sys.platform == "win32":
            cands += [strata_data_dir() / "bin" / "strata.cmd", strata_data_dir() / "bin" / "strata.exe"]
        return [c for c in cands if c]

    def detect(self, custom_path: Optional[str] = None) -> LauncherStatus:
        cands = [Path(custom_path).expanduser()] if custom_path else self._candidates()
        path = next((p for p in cands if Path(p).is_file()), None)
        if not path:
            return LauncherStatus(installed=False, message="Strata(strata 명령)가 설치되어 있지 않아요.")
        out = run_capture([str(path), "--version"], timeout=30) or ""
        m = VERSION_RE.search(out)
        return LauncherStatus(installed=True, path=Path(path), version=m.group(1) if m else "설치됨")

    def install_plans(self, system):
        return [
            InstallPlan("공식 설치 스크립트로 터미널 도구 설치 (추천)",
                        [CommandStep(install_command(), "Strata 터미널 도구 설치 (install.sh)")],
                        note=f"설치 위치: {strata_data_dir()} · 명령: {strata_bin_dir() / 'strata'} "
                             "(관리자 권한 필요 없음). 모델은 받지 않아요."),
            InstallPlan("Strata 데스크톱 앱 받기 (다운로드 페이지)", [OpenUrlStep(RELEASES)],
                        note="앱으로 모델을 고르고 받으면, 준비된 모델이 라마런처 목록에도 나타나요."),
        ]

    def update_plans(self, system, status):
        if not status.installed or not status.path:
            return []
        return [InstallPlan("strata update (엔진·터미널 도구 업데이트)",
                            [CommandStep([str(status.path), "update"], "strata update")],
                            note="새 엔진은 시험 실행에 통과한 뒤에만 바뀌어요.")]

    def uninstall_plans(self, status):
        if not status.installed:
            return []
        steps = [RemovePathStep(strata_data_dir() / "terminal", "Strata 터미널 도구 폴더 삭제")]
        link = strata_bin_dir() / "strata"
        if sys.platform != "win32" and (link.is_symlink() or link.is_file()):
            steps.append(RemovePathStep(link, "strata 명령 링크 삭제"))
        return [InstallPlan("터미널 도구만 지우기", steps,
                            note=f"모델·엔진 부품({strata_data_dir()}의 나머지)과 데스크톱 앱은 그대로 남아요.")]

    def serve_spec(self, status, model, opts, system=None) -> ServeSpec:
        from ..model_library import is_strata_config, _read_json
        if not is_strata_config(Path(model)):
            raise ValueError("Strata 실행 설정(strata-*.json)을 골라 주세요. 모델은 Strata 앱이나 'strata launch'로 먼저 준비해요.")
        cfg = _read_json(Path(model))
        args = ["serve", "--profile", str(model), "--host", opts.host, "--port", str(opts.port)]
        env = {"STRATA_API_KEY": opts.api_key} if opts.api_key else {}
        notes = ["Strata는 문맥 길이·GPU 설정을 실행 설정 파일(Strata 앱·strata launch에서 정한 값)대로 써요. "
                 "아래 옵션 중 대부분은 쓰이지 않아요.",
                 "큰 모델은 올라오는 데 몇 분 걸릴 수 있어요. 다 올라오면 서버가 '실행 중'으로 바뀌어요."]
        name = opts.alias or str(cfg.get("model_name") or Path(model).stem.removeprefix("strata-"))
        return ServeSpec(program=str(status.path), args=args, host=opts.host, port=opts.port, env=env,
                         health_path="/health", model_name=name, notes=notes)
