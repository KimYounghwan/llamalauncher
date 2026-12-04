"""uzu (Mirai): Apple Silicon 전용 고성능 추론 엔진 (Rust + Metal). https://github.com/trymirai/uzu

- 명령줄 도구 이름은 `mirai`. `mirai server --model <ID|저장소|폴더> --host --port` 로 OpenAI 호환 서버를 연다.
- 모델은 Mirai 전용 양자화 형식(huggingface.co/trymirai)이고, mirai가 직접 받아 ~/.cache/mirai/models 에 둔다.
- 엔드포인트: /v1/chat/completions(스트리밍·도구 호출), /v1/models. API 키·문맥 길이 옵션은 없다.
"""

from __future__ import annotations

import platform
import re
import sys
from pathlib import Path
from typing import Optional

from .base import (
    CommandStep, GithubReleaseStep, InstallPlan, Launcher, LauncherStatus, RemovePathStep, ServeSpec, bin_dir,
    brew_plan, has_brew, is_brew_path, run_capture, which,
)

REPO = "trymirai/uzu"
CLI_ASSET = "mirai-aarch64-apple-darwin.tar.gz"
MIN_MACOS = 26
MAC_APP_CLI = Path("/Applications/Mirai.app/Contents/Resources/bin/mirai")
VERSION_RE = re.compile(r"(\d+\.\d+\.\d+[\w.\-]*)")


def macos_major() -> int:
    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except (ValueError, IndexError):
        return 0


def pick_cli_asset(names: list[str]) -> list[str]:
    """GitHub 배포에서 Apple Silicon용 명령줄 도구 압축 파일만 고른다 (앱 dmg는 받지 않음)."""
    return [CLI_ASSET] if CLI_ASSET in names else []


class UzuLauncher(Launcher):
    id = "uzu"
    name = "uzu (Mirai)"
    description = ("Apple Silicon 전용 고성능 엔진 (Rust + Metal). 같은 모델을 llama.cpp보다 빠르게 돌리는 걸 목표로 해요. "
                   "Mirai 전용 형식 모델(huggingface.co/trymirai)을 써요.")
    homepage = "https://github.com/trymirai/uzu"
    platforms = ("darwin",)
    formats = ("uzu",)
    default_port = 8000
    model_is_dir = True

    def _exe(self) -> Path:
        return bin_dir(self.id) / "mirai"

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
            path = next((p for p in (self._exe(), which("mirai"), Path("/opt/homebrew/bin/mirai"), MAC_APP_CLI)
                         if p and Path(p).is_file()), None)
        if not path or not Path(path).is_file():
            return LauncherStatus(installed=False, message="uzu(mirai)가 설치되어 있지 않아요.")
        out = run_capture([str(path), "--version"]) or ""
        m = VERSION_RE.search(out)
        return LauncherStatus(installed=True, path=Path(path), version=m.group(1) if m else "설치됨")

    def _github_plan(self, label: str) -> InstallPlan:
        return InstallPlan(label, [GithubReleaseStep(
            repo=REPO, dest=bin_dir(self.id), picker=pick_cli_asset, desc="uzu 명령줄 도구(mirai) 받기")],
            note=f"설치 위치: {bin_dir(self.id)} (명령줄 도구만 받아요. Mirai 앱은 설치하지 않아요)")

    def install_plans(self, system):
        plans = [self._github_plan("GitHub에서 명령줄 도구만 받기 (추천)")]
        brew = has_brew()
        if brew:
            p = brew_plan(brew, "mirai", cask=True)
            p.label = "Homebrew로 Mirai 앱과 함께 설치"
            p.note = "Mirai 채팅 앱(/Applications/Mirai.app)과 mirai 명령이 함께 설치돼요."
            plans.append(p)
        return plans

    def update_plans(self, system, status):
        if status.path == self._exe():
            return [self._github_plan("최신 버전으로 업데이트")]
        brew = has_brew()
        if brew and (is_brew_path(status.path) or status.path == MAC_APP_CLI):
            return [InstallPlan("Homebrew로 업데이트", [CommandStep([str(brew), "upgrade", "--cask", "mirai"],
                                                                 "brew upgrade --cask mirai")])]
        return []

    def uninstall_plans(self, status):
        if status.path == self._exe():
            return [InstallPlan("라마런처가 받은 파일 지우기", [RemovePathStep(bin_dir(self.id), "uzu 폴더 삭제")],
                                note="받은 모델(~/.cache/mirai)은 그대로 남아요. [내 모델]에서 지울 수 있어요.")]
        brew = has_brew()
        if brew and (is_brew_path(status.path) or status.path == MAC_APP_CLI):
            return [InstallPlan("Homebrew로 제거", [CommandStep([str(brew), "uninstall", "--cask", "mirai"],
                                                              "brew uninstall --cask mirai")])]
        return []

    def pull_plan(self, status: LauncherStatus, model: str) -> InstallPlan:
        """모델 받기: mirai는 받기 전용 명령이 없어서, 짧은 질문을 한 번 보내 받기+확인을 같이 한다."""
        return InstallPlan(f"uzu로 받기: {model}", [CommandStep(
            [str(status.path), "--model", model, "--no-tools", "--message", "Say hi in one word."],
            f"mirai --model {model} (받은 뒤 짧게 한 번 답해 봐요)")],
            note="모델은 ~/.cache/mirai/models 에 저장돼요. 받는 동안 진행률이 따로 표시되지 않을 수 있어요. "
                 "다 받으면 [내 모델]과 [서버] 목록에 나타나요.")

    def serve_spec(self, status, model, opts, system=None) -> ServeSpec:
        args = ["server", "--model", model, "--host", opts.host, "--port", str(opts.port)]
        notes = ["uzu는 문맥 길이·GPU 설정을 스스로 정해요. 아래 옵션 중 대부분은 쓰이지 않아요.",
                 "처음 실행할 때 모델을 아직 안 받았다면 먼저 받느라 시간이 걸려요."]
        if opts.api_key:
            notes.append("⚠️ uzu는 API 키를 지원하지 않아요. 다른 컴퓨터에 공개하지 마세요.")
        name = Path(model).parent.name if Path(model).is_dir() else model
        return ServeSpec(program=str(status.path), args=args, host=opts.host, port=opts.port,
                         health_path="/v1/models", model_name=opts.alias or name, notes=notes)
