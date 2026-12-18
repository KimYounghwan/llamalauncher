"""oMLX: Apple Silicon용 MLX 추론 서버 (연속 배치, SSD KV 캐시, 웹 관리 화면). https://github.com/jundot/omlx

- 설치: macOS 앱(.dmg, ~/.omlx/bin/omlx 명령 함께 설치) 또는 Homebrew(jundot/omlx 탭).
- 실행: `omlx serve --model-dir <폴더> --host --port`. 모델 하나가 아니라 '모델 폴더들이 든 폴더'를 받는다.
  라마런처는 고른 모델 하나만 보이도록 전용 폴더에 바로가기(심볼릭 링크)를 만들어 넘긴다.
- 엔드포인트: OpenAI 호환 /v1, Anthropic 호환 /v1/messages, 웹 관리·채팅 화면 /admin.
"""

from __future__ import annotations

import os
import platform
import re
import sys
from pathlib import Path
from typing import Optional

from .base import (
    CommandStep, InstallPlan, Launcher, LauncherStatus, OpenUrlStep, ServeSpec, app_home, has_brew, is_brew_path,
    run_capture, which,
)

TAP = "jundot/omlx"
TAP_URL = "https://github.com/jundot/omlx"
FORMULA = "jundot/omlx/omlx"
RELEASES = "https://github.com/jundot/omlx/releases"
APP_SHIM = Path.home() / ".omlx" / "bin" / "omlx"
MIN_MACOS = 15
VERSION_RE = re.compile(r"(\d+\.\d+\.\d+[\w.\-]*)")


def macos_major() -> int:
    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except (ValueError, IndexError):
        return 0


def has_metal_compiler() -> bool:
    """oMLX 전용 커널(Qwen3.5·GLM 등 가속)을 빌드하려면 Xcode의 Metal 컴파일러가 필요하다."""
    import subprocess
    try:   # `xcrun -f metal`은 Metal 도구가 없어도 경로를 돌려주므로 실제로 실행해 본다
        return subprocess.run(["xcrun", "metal", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def has_xcode() -> bool:
    """전체 Xcode가 있는지 (Command Line Tools만으로는 Metal 도구를 받을 수 없다)."""
    out = (run_capture(["xcode-select", "-p"], timeout=10) or "").strip()
    return out.endswith("/Contents/Developer") and Path(out).is_dir()


def base_path() -> Path:
    return app_home() / "omlx"


def serve_dir(model: Path) -> Path:
    """고른 모델 하나만 든 전용 폴더 (oMLX는 폴더 안의 모델을 모두 찾아 목록에 올린다)."""
    return app_home() / "omlx-serve" / model.name


def prepare_model_dir(model: Path) -> Path:
    d = serve_dir(model)
    d.mkdir(parents=True, exist_ok=True)
    for old in d.iterdir():                      # 예전에 만든 바로가기만 정리 (실제 파일은 건드리지 않음)
        if old.is_symlink():
            old.unlink()
    link = d / model.name
    os.symlink(model, link, target_is_directory=True)
    return d


class OmlxLauncher(Launcher):
    id = "omlx"
    name = "oMLX"
    description = ("Apple Silicon 전용 MLX 서버. 여러 요청을 한꺼번에 처리하고 대화 기록(KV 캐시)을 SSD에 저장해 "
                   "코딩 도구처럼 긴 대화를 반복할 때 빨라요. 웹 관리·채팅 화면(/admin)이 함께 있어요 (MLX 형식 모델).")
    homepage = TAP_URL
    platforms = ("darwin",)
    formats = ("mlx",)
    default_port = 8000
    model_is_dir = True
    web_ui = True
    web_ui_path = "/admin/chat"

    def availability(self, system):
        if sys.platform != "darwin":
            return False, "Apple Silicon 맥 전용이에요."
        if (system and system.arch not in ("arm64", "aarch64")) or platform.machine() not in ("arm64", "aarch64"):
            return False, "Apple Silicon(M1 이후) 맥에서만 동작해요."
        if macos_major() and macos_major() < MIN_MACOS:
            return False, f"macOS {MIN_MACOS} 이상이 필요해요 (지금 {platform.mac_ver()[0]})."
        return True, ""

    def detect(self, custom_path: Optional[str] = None) -> LauncherStatus:
        if custom_path:
            path = Path(custom_path).expanduser()
        else:
            path = next((p for p in (which("omlx"), Path("/opt/homebrew/bin/omlx"), APP_SHIM)
                         if p and Path(p).is_file()), None)
        if not path or not Path(path).is_file():
            return LauncherStatus(installed=False, message="oMLX가 설치되어 있지 않아요.")
        out = run_capture([str(path), "--version"], timeout=30) or ""
        m = VERSION_RE.search(out)
        return LauncherStatus(installed=True, path=Path(path), version=m.group(1) if m else "설치됨")

    def _brew_install(self, brew: Path, mode: str) -> InstallPlan:
        """mode: kernels(바로 커널 포함) | toolchain(Metal 도구부터 받고 커널 포함) | plain(커널 없이)."""
        env = {"HOMEBREW_NO_AUTO_UPDATE": "1"}
        steps = [CommandStep([str(brew), "tap", TAP, TAP_URL], f"brew tap {TAP}", env=env)]
        if mode == "toolchain":
            steps.append(CommandStep(["xcodebuild", "-downloadComponent", "MetalToolchain"],
                                     "xcodebuild -downloadComponent MetalToolchain (Xcode의 Metal 도구 받기)"))
            steps.append(CommandStep(["/bin/sh", "-c", 'rm -f "${TMPDIR:-/tmp}/xcrun_db"'], "xcrun 캐시 정리"))
        if mode == "plain":
            # 커널 없이 설치하면 brew가 [y/N]을 묻는다 → 미리 y를 넣어 준다
            steps.append(CommandStep(["/bin/sh", "-c", f'echo y | "{brew}" install {FORMULA}'],
                                     f"brew install {FORMULA} (전용 커널 없이)", env=env))
            return InstallPlan("Homebrew로 설치 (전용 커널 없이)", steps,
                               note="Xcode가 없어서 전용 커널 없이 설치해요. Qwen3.5·Qwen4·GLM 같은 모델은 많이 느릴 수 있어요. "
                                    "전용 커널이 미리 들어 있는 oMLX 앱(.dmg)을 추천해요.")
        steps.append(CommandStep([str(brew), "install", FORMULA, "--with-custom-kernel"],
                                 f"brew install {FORMULA} --with-custom-kernel", env=env))
        note = "전용 커널을 이 컴퓨터에서 빌드해서 몇 분 걸려요. Qwen3.5·Qwen4·GLM 같은 모델이 훨씬 빨라져요."
        if mode == "toolchain":
            note = "Xcode에 Metal 도구(약 700MB)를 먼저 받고 " + note
        return InstallPlan("Homebrew로 설치 (전용 커널 포함, 추천)", steps, note=note)

    def install_plans(self, system):
        plans = []
        brew = has_brew()
        if brew:
            if has_metal_compiler():
                plans.append(self._brew_install(brew, "kernels"))
            elif has_xcode():
                plans.append(self._brew_install(brew, "toolchain"))
        plans.append(InstallPlan("oMLX 앱 받기 (다운로드 페이지)", [OpenUrlStep(RELEASES, "oMLX 배포 페이지 열기")],
                                 note="앱을 설치하면 ~/.omlx/bin/omlx 명령도 함께 생겨요. 전용 커널이 미리 들어 있어요."))
        if brew and not has_xcode():
            plans.append(self._brew_install(brew, "plain"))
        return plans

    def update_plans(self, system, status):
        brew = has_brew()
        if brew and is_brew_path(status.path):
            return [InstallPlan("Homebrew로 업데이트", [
                CommandStep([str(brew), "update"], "brew update"),
                CommandStep([str(brew), "upgrade", "omlx"], "brew upgrade omlx", env={"HOMEBREW_NO_AUTO_UPDATE": "1"})])]
        if status.path == APP_SHIM:
            return [InstallPlan("oMLX 앱에서 업데이트", [OpenUrlStep(RELEASES)],
                                note="oMLX 앱 메뉴의 업데이트 기능을 써도 돼요.")]
        return []

    def uninstall_plans(self, status):
        brew = has_brew()
        if brew and is_brew_path(status.path):
            return [InstallPlan("Homebrew로 제거", [CommandStep([str(brew), "uninstall", "omlx"], "brew uninstall omlx")],
                                note="oMLX 설정(~/.omlx)과 모델은 그대로 남아요.")]
        return []

    def serve_spec(self, status, model, opts, system=None) -> ServeSpec:
        mp = Path(model)
        mdir = prepare_model_dir(mp)
        # 라마런처 전용 데이터 폴더를 써서, 따로 쓰는 oMLX 앱의 설정(~/.omlx)을 바꾸지 않는다
        args = ["serve", "--model-dir", str(mdir), "--host", opts.host, "--port", str(opts.port),
                "--base-path", str(base_path())]
        if opts.api_key:
            args += ["--api-key", opts.api_key]
        if opts.parallel > 1:
            args += ["--max-concurrent-requests", str(opts.parallel)]
        notes = ["oMLX는 문맥 길이·GPU 설정을 스스로 정해요. 아래 옵션 중 일부는 쓰이지 않아요.",
                 f"웹 관리·채팅 화면: http://{'127.0.0.1' if opts.host in ('0.0.0.0', '::') else opts.host}:{opts.port}/admin",
                 f"oMLX 설정·캐시는 {base_path()}에 따로 둬요 (oMLX 앱의 ~/.omlx 설정은 건드리지 않아요)."]
        if opts.host not in ("127.0.0.1", "localhost", "::1") and not opts.api_key:
            notes.append("⚠️ oMLX는 API 키 없이 다른 컴퓨터에 공개하는 실행을 거부해요. API 키를 정해 주세요.")
        return ServeSpec(program=str(status.path), args=args, host=opts.host, port=opts.port,
                         health_path="/health", model_name=mp.name, notes=notes)
