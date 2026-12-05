"""개발 도구 바로 실행.

- 터미널 도구 (Claude Code·Codex·Aider·OpenCode): 고른 폴더에서 새 터미널 창을 열고, 연결 설정을 '그 창에만'
  환경 변수·명령 옵션으로 넣어 도구를 실행한다. 전역 설정 파일(~/.claude/settings.json 등)은 바꾸지 않는다.
  · macOS/Linux: 실행 스크립트를 만들어 터미널로 연다. 스크립트는 시작하자마자 스스로 지워서 API 키가 파일로 남지 않는다.
    (.command 파일을 `open`으로 여는 방식이라 macOS 자동화 권한 창이 뜨지 않는다)
  · Windows: 새 명령 프롬프트 창에 환경 변수를 직접 넘겨 실행한다 (파일을 만들지 않음).
- 앱 (Cursor·Zed·VS Code·JetBrains): 앱을 연다. 폴더를 골랐으면 그 폴더를 함께 연다.

템플릿(app/data/integrations/*.json)의 "launch" 항목
  {"type": "terminal", "command": "claude", "args": [...], "env": {...}, "unset": [...],
   "files": [{"name": "x.json", "template": {...}}]}       # 파일 경로는 {FILE:x.json}로 쓴다 (비밀값 넣지 말 것)
  {"type": "app", "name": "VS Code", "mac_apps": [...], "commands": [...], "win_paths": [...]}
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .base import Context, expand_path, render

SECRET_KEYS = ("KEY", "TOKEN", "SECRET")
LINUX_TERMINALS: list[tuple[str, list[str]]] = [
    ("x-terminal-emulator", ["-e"]), ("gnome-terminal", ["--"]), ("konsole", ["-e"]), ("xfce4-terminal", ["-x"]),
    ("kitty", []), ("alacritty", ["-e"]), ("wezterm", ["start", "--"]), ("foot", []), ("xterm", ["-e"]),
]
MAC_APP_DIRS = (Path("/Applications"), Path.home() / "Applications")


class LaunchError(Exception):
    """실행할 수 없을 때 (사용자에게 보여줄 문장)."""


@dataclass
class LaunchSpec:
    type: str                                   # terminal | app
    name: str = ""
    command: str = ""
    args: list = field(default_factory=list)
    env: dict = field(default_factory=dict)
    unset: list = field(default_factory=list)
    files: list = field(default_factory=list)
    mac_apps: list = field(default_factory=list)
    commands: list = field(default_factory=list)
    win_paths: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["LaunchSpec"]:
        if not d:
            return None
        return cls(type=d.get("type", "terminal"), name=d.get("name", ""), command=d.get("command", ""),
                   args=list(d.get("args", [])), env=dict(d.get("env", {})), unset=list(d.get("unset", [])),
                   files=list(d.get("files", [])), mac_apps=list(d.get("mac_apps", [])),
                   commands=list(d.get("commands", [])), win_paths=list(d.get("win_paths", [])))


@dataclass
class TerminalPlan:
    title: str
    program: str
    args: list[str]
    env: dict[str, str]
    unset: list[str]
    cwd: Path
    banner: str = ""

    def command_line(self, mask: bool = True) -> str:
        """화면에 보여줄 명령 (API 키는 가린다)."""
        lines = [f"cd {shlex.quote(str(self.cwd))}"]
        lines += [f"unset {k}" for k in self.unset]
        for k, v in self.env.items():
            shown = mask_value(k, v) if mask else v
            lines.append(f"export {k}={shlex.quote(shown)}")
        lines.append(" ".join(shlex.quote(x) for x in [Path(self.program).name, *self.args]))
        return "\n".join(lines)


def mask_value(key: str, value: str) -> str:
    if any(s in key.upper() for s in SECRET_KEYS) and value and value != "sk-local":
        return value[:4] + "…" + "•" * 4
    return value


def _str(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


# ---------------------------------------------------------------- 터미널 도구
def find_program(command: str) -> Optional[str]:
    """명령의 전체 경로 (Finder에서 연 앱이라도 envpath.fix_path로 PATH가 보강되어 있다)."""
    return shutil.which(command) if command else None


def terminal_plan(spec: LaunchSpec, name: str, ctx: Context, cwd: Path, files_dir: Path,
                  program: Optional[str] = None, write_files: bool = True) -> TerminalPlan:
    program = program or find_program(spec.command)
    if not program:
        raise LaunchError(f"{name} 명령({spec.command})을 찾지 못했어요. 먼저 설치해 주세요.")
    cwd = Path(cwd).expanduser()
    if not cwd.is_dir():
        raise LaunchError(f"작업 폴더가 없어요: {cwd}")
    files: dict[str, str] = {}
    if spec.files and write_files:
        files_dir.mkdir(parents=True, exist_ok=True)
    for f in spec.files:
        p = files_dir / f["name"]
        files[f"{{FILE:{f['name']}}}"] = str(p)
        if write_files:
            p.write_text(json.dumps(render(f["template"], ctx), ensure_ascii=False, indent=2), encoding="utf-8")

    def fill(s: Any) -> str:
        s = _str(render(s, ctx))
        for k, v in files.items():
            s = s.replace(k, v)
        return s

    env = {k: fill(v) for k, v in (render(spec.env, ctx) or {}).items()}
    args = [fill(a) for a in spec.args]
    banner = f"🦙 라마런처: {name} → {ctx.base_url} (모델 {ctx.model})"
    return TerminalPlan(title=name, program=program, args=args, env=env, unset=list(spec.unset), cwd=cwd,
                        banner=banner)


def posix_script(plan: TerminalPlan, path_env: str) -> str:
    q = shlex.quote
    lines = ["#!/bin/bash", "# 라마런처가 만든 실행 스크립트 — 시작하자마자 스스로 지워져요.", 'rm -f -- "$0"',
             f"export PATH={q(path_env)}", f"cd {q(str(plan.cwd))} || exit 1"]
    lines += [f"unset {k}" for k in plan.unset]
    lines += [f"export {k}={q(v)}" for k, v in plan.env.items()]
    lines += [f"printf '\\033]0;%s\\007' {q(plan.title + ' · 라마런처')}", f"echo {q(plan.banner)}",
              "echo 'ℹ️  이 창에서만 라마런처 서버에 연결돼요. 평소 설정 파일은 그대로예요.'", "echo",
              " ".join(q(x) for x in [plan.program, *plan.args]),
              "echo",
              f"echo {q(f'[{plan.title} 종료] 이 창은 같은 연결 설정으로 계속 쓸 수 있어요.')}",
              'exec "${SHELL:-/bin/bash}" -i']
    return "\n".join(lines) + "\n"


def write_script(plan: TerminalPlan, scripts_dir: Path, path_env: str, suffix: str) -> Path:
    scripts_dir.mkdir(parents=True, exist_ok=True)
    # 예전에 실행되지 못하고 남은 스크립트(키가 들어 있을 수 있음)를 정리
    for old in scripts_dir.glob("launch-*"):
        try:
            if time.time() - old.stat().st_mtime > 60:
                old.unlink()
        except OSError:
            pass
    path = scripts_dir / f"launch-{int(time.time() * 1000)}{suffix}"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(posix_script(plan, path_env))
    os.chmod(path, stat.S_IRWXU)
    return path


def linux_terminal() -> Optional[tuple[str, list[str]]]:
    for cmd, flags in LINUX_TERMINALS:
        exe = shutil.which(cmd)
        if exe:
            return exe, flags
    return None


def windows_command(plan: TerminalPlan) -> str:
    inner = subprocess.list2cmdline([plan.program, *plan.args])
    return f'cmd.exe /k "title {plan.title} & {inner}"'


def launch_terminal(plan: TerminalPlan, scripts_dir: Path, platform: str = sys.platform,
                    popen: Callable[..., Any] = subprocess.Popen) -> None:
    if platform == "win32":
        env = {k: v for k, v in os.environ.items() if k not in plan.unset}
        env.update(plan.env)
        popen(windows_command(plan), cwd=str(plan.cwd), env=env,
              creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0x10))
        return
    path_env = os.environ.get("PATH", "")
    if platform == "darwin":
        script = write_script(plan, scripts_dir, path_env, ".command")
        popen(["open", str(script)])
        return
    term = linux_terminal()
    if not term:
        raise LaunchError("터미널 앱을 찾지 못했어요 (gnome-terminal, konsole, xterm 등). 아래 명령을 복사해 직접 실행해 주세요.")
    script = write_script(plan, scripts_dir, path_env, ".sh")
    exe, flags = term
    popen([exe, *flags, "bash", str(script)])


# ---------------------------------------------------------------- 앱
def find_app(spec: LaunchSpec, platform: str = sys.platform) -> Optional[list[str]]:
    """앱을 여는 명령 앞부분 (뒤에 폴더를 붙일 수 있음). 못 찾으면 None."""
    if platform == "darwin":
        for name in spec.mac_apps:
            for d in MAC_APP_DIRS:
                app = d / f"{name}.app"
                if app.is_dir():
                    return ["open", "-a", str(app)]
    for c in spec.commands:
        exe = shutil.which(c)
        if exe:
            return [exe]
    if platform == "win32":
        for p in spec.win_paths:
            exe = expand_path(p)
            if exe.is_file():
                return [str(exe)]
    return None


def launch_app(spec: LaunchSpec, name: str, folder: Optional[Path], platform: str = sys.platform,
               popen: Callable[..., Any] = subprocess.Popen) -> None:
    argv = find_app(spec, platform)
    if not argv:
        raise LaunchError(f"{spec.name or name} 앱을 찾지 못했어요. 먼저 설치해 주세요.")
    if folder:
        folder = Path(folder).expanduser()
        if not folder.is_dir():
            raise LaunchError(f"폴더가 없어요: {folder}")
        argv = [*argv, str(folder)]
    popen(argv)
