"""Finder·Dock에서 연 macOS 앱은 PATH가 /usr/bin:/bin 정도뿐이라 brew·python3·CLI 도구를 못 찾는다.
터미널(로그인 셸)과 같은 PATH를 쓰도록 맞춘다."""

from __future__ import annotations

import os
import subprocess
import sys

EXTRA_DIRS = ["/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin",
              "/Library/Frameworks/Python.framework/Versions/Current/bin",
              os.path.expanduser("~/.local/bin"), os.path.expanduser("~/.pyenv/shims"),
              os.path.expanduser("~/.cargo/bin")]
MARK = "__LLAMALAUNCHER_PATH__"


def login_shell_path(timeout: float = 5.0) -> str:
    """사용자의 로그인 셸이 쓰는 PATH (실패하면 빈 문자열)."""
    shell = os.environ.get("SHELL") or ("/bin/zsh" if sys.platform == "darwin" else "/bin/bash")
    try:
        out = subprocess.run([shell, "-l", "-i", "-c", f"echo {MARK}${{PATH}}{MARK}"], capture_output=True, text=True,
                             timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return ""
    s = out.stdout
    if s.count(MARK) >= 2:
        return s.split(MARK)[1].strip()
    return ""


def merged_path(current: str, shell_path: str, extra: list[str] | None = None) -> str:
    """지금 PATH + 로그인 셸 PATH + 흔한 설치 위치를 순서를 지켜 중복 없이 합친다. 셸 PATH가 앞선다."""
    parts: list[str] = []
    for chunk in (shell_path, current, os.pathsep.join(extra if extra is not None else EXTRA_DIRS)):
        for p in chunk.split(os.pathsep):
            if p and p not in parts:
                parts.append(p)
    return os.pathsep.join(parts)


def fix_path() -> None:
    """macOS·Linux 앱 시작 때 한 번 호출한다 (Windows는 PATH가 이미 사용자 설정을 따른다)."""
    if sys.platform == "win32":
        return
    extra = [d for d in EXTRA_DIRS if os.path.isdir(d)]
    os.environ["PATH"] = merged_path(os.environ.get("PATH", ""), login_shell_path(), extra)
