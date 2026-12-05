"""연동 탭 '바로 실행' 테스트."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from llamalauncher.app.core.integrations import Context, load_all
from llamalauncher.app.core.integrations import launch as L

CTX = Context(base_url="http://127.0.0.1:8080", model="qwen-test", api_key="secret-key-123", context=32768,
              anthropic_base_url="http://127.0.0.1:9080", running=True)


def _items():
    return {i.id: i for i in load_all()}


def test_launch_specs_present():
    items = _items()
    terminal = {k for k, i in items.items() if i.launch.get("type") == "terminal"}
    apps = {k for k, i in items.items() if i.launch.get("type") == "app"}
    assert terminal == {"claude_code", "codex", "aider", "opencode"}
    assert apps == {"cursor", "zed", "cline", "continue", "copilot", "jetbrains"}
    assert not items["generic"].launch and not items["openwebui"].launch


def test_claude_code_plan_env_only(tmp_path):
    it = _items()["claude_code"]
    plan = L.terminal_plan(L.LaunchSpec.from_dict(it.launch), it.name, CTX, tmp_path, tmp_path / "f", program="/bin/claude")
    assert plan.env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9080"
    assert plan.env["ANTHROPIC_AUTH_TOKEN"] == "secret-key-123"
    assert plan.env["ANTHROPIC_MODEL"] == "qwen-test"
    assert plan.env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "32768"
    assert "ANTHROPIC_API_KEY" in plan.unset
    shown = plan.command_line(mask=True)
    assert "secret-key-123" not in shown and "secr…" in shown
    assert "secret-key-123" in plan.command_line(mask=False)


def test_codex_and_opencode_plans(tmp_path):
    items = _items()
    files = tmp_path / "files"
    cx = L.terminal_plan(L.LaunchSpec.from_dict(items["codex"].launch), "Codex", CTX, tmp_path, files, program="codex")
    assert 'model_providers.llamalauncher.base_url="http://127.0.0.1:8080/v1"' in cx.args
    assert cx.args[-2:] == ["-m", "qwen-test"] and cx.env["LLAMALAUNCHER_API_KEY"] == "secret-key-123"
    oc = L.terminal_plan(L.LaunchSpec.from_dict(items["opencode"].launch), "OpenCode", CTX, tmp_path, files,
                         program="opencode")
    cfg_path = Path(oc.env["OPENCODE_CONFIG"])
    cfg = json.loads(cfg_path.read_text())
    assert cfg["provider"]["llamalauncher"]["options"]["apiKey"] == "{env:LLAMALAUNCHER_API_KEY}"
    assert cfg["provider"]["llamalauncher"]["models"]["qwen-test"]["limit"]["context"] == 32768
    assert "secret-key-123" not in cfg_path.read_text()   # 남는 파일에는 키가 없다
    ad = L.terminal_plan(L.LaunchSpec.from_dict(items["aider"].launch), "Aider", CTX, tmp_path, files, program="aider")
    meta = Path(ad.args[ad.args.index("--model-metadata-file") + 1])
    assert json.loads(meta.read_text())["openai/qwen-test"]["max_input_tokens"] == 32768


def test_preview_does_not_write_files(tmp_path):
    it = _items()["opencode"]
    L.terminal_plan(L.LaunchSpec.from_dict(it.launch), it.name, CTX, tmp_path, tmp_path / "f", program="x",
                    write_files=False)
    assert not (tmp_path / "f").exists()


def test_missing_program_and_folder(tmp_path):
    spec = L.LaunchSpec(type="terminal", command="definitely-not-a-real-cmd-xyz")
    with pytest.raises(L.LaunchError, match="찾지 못했어요"):
        L.terminal_plan(spec, "X", CTX, tmp_path, tmp_path)
    with pytest.raises(L.LaunchError, match="작업 폴더"):
        L.terminal_plan(spec, "X", CTX, tmp_path / "nope", tmp_path, program="/bin/echo")


@pytest.mark.skipif(sys.platform == "win32", reason="bash 스크립트")
def test_posix_script_runs_and_deletes_itself(tmp_path):
    work = tmp_path / "my project"
    work.mkdir()
    out = tmp_path / "out.txt"
    plan = L.TerminalPlan(title="T", program="/bin/sh", args=["-c", f"pwd > '{out}'; env >> '{out}'"],
                          env={"MY_KEY": "it's secret", "B": "2"}, unset=["DROP_ME"], cwd=work, banner="hi")
    script = L.write_script(plan, tmp_path / "scripts", os.environ["PATH"], ".sh")
    assert oct(script.stat().st_mode & 0o777) == "0o700"
    env = dict(os.environ, DROP_ME="1", SHELL="/usr/bin/true")
    subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, timeout=20)
    assert not script.exists()
    text = out.read_text()
    assert str(work) in text and "MY_KEY=it's secret" in text and "B=2" in text and "DROP_ME" not in text


def test_old_scripts_cleaned(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    old = d / "launch-1.command"
    old.write_text("x")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    plan = L.TerminalPlan(title="T", program="/bin/true", args=[], env={}, unset=[], cwd=tmp_path)
    L.write_script(plan, d, "/bin", ".command")
    assert not old.exists()


def test_launch_terminal_per_platform(tmp_path):
    plan = L.TerminalPlan(title="Claude Code", program=r"C:\Program Files\x\claude.cmd", args=["-c", 'a="b c"'],
                          env={"K": "v"}, unset=["ANTHROPIC_API_KEY"], cwd=tmp_path)
    calls = []
    L.launch_terminal(plan, tmp_path / "s", platform="win32", popen=lambda *a, **k: calls.append((a, k)))
    (cmd,), kw = calls[0]
    assert cmd.startswith('cmd.exe /k "title Claude Code & "C:\\Program Files\\x\\claude.cmd"')
    assert kw["env"]["K"] == "v" and "ANTHROPIC_API_KEY" not in kw["env"]
    assert not (tmp_path / "s").exists()          # Windows는 파일을 만들지 않는다

    calls.clear()
    L.launch_terminal(plan, tmp_path / "s", platform="darwin", popen=lambda a, **k: calls.append(a))
    assert calls[0][0] == "open" and calls[0][1].endswith(".command")


def test_find_and_launch_app(tmp_path, monkeypatch):
    apps = tmp_path / "Applications"
    (apps / "Zed.app").mkdir(parents=True)
    monkeypatch.setattr(L, "MAC_APP_DIRS", (apps,))
    spec = L.LaunchSpec(type="app", name="Zed", mac_apps=["Zed"], commands=["definitely-not-zed"])
    assert L.find_app(spec, "darwin") == ["open", "-a", str(apps / "Zed.app")]
    calls = []
    L.launch_app(spec, "Zed", tmp_path, platform="darwin", popen=calls.append)
    assert calls[-1] == ["open", "-a", str(apps / "Zed.app"), str(tmp_path)]
    L.launch_app(spec, "Zed", None, platform="darwin", popen=calls.append)
    assert calls[-1] == ["open", "-a", str(apps / "Zed.app")]
    with pytest.raises(L.LaunchError):
        L.launch_app(L.LaunchSpec(type="app", name="없는앱", mac_apps=["Nope"]), "x", None, platform="darwin",
                     popen=calls.append)


def test_uzu_blocks_claude_code_and_codex():
    items = _items()
    ctx = Context(engine_id="uzu", engine_name="uzu (Mirai)", context=32768, running=True)
    for tid in ("claude_code", "codex"):
        assert any(c.level == "error" and "uzu" in c.text for c in items[tid].check(ctx))
    assert not any(c.level == "error" for c in items["opencode"].check(ctx))


def test_integrations_tab_launch_ui(qapp, tmp_path, monkeypatch):
    from tests.test_manage import _window
    w = _window(qapp, tmp_path, monkeypatch)
    tab = w.integrations
    ids = [i.id for i in tab.items]
    tab.list.setCurrentRow(ids.index("claude_code"))
    assert not tab.launch_box.isHidden()
    assert "터미널" in tab.launch_btn.text()
    assert "ANTHROPIC_BASE_URL" in tab.cmd_view.toPlainText()
    tab.list.setCurrentRow(ids.index("generic"))
    assert tab.launch_box.isHidden()
    tab.list.setCurrentRow(ids.index("cursor"))
    assert "Cursor" in tab.launch_btn.text() and tab.cmd_view.isHidden()
    # 폴더 기억
    tab.dir_edit.setText(str(tmp_path))
    tab._remember_dir()
    assert w.settings.launch_dirs["cursor"] == str(tmp_path)

    # 서버가 꺼져 있을 때 [서버 켜고 실행] → 켜지지 않으면 대기 취소
    tab.list.setCurrentRow(ids.index("claude_code"))
    tab.launch_btn.setEnabled(True)
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "exec", lambda self: (setattr(self, "_picked", self.buttons()[0]), 0)[1])
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: next(
        b for b in self.buttons() if b.text() == "서버 켜고 실행"))
    tab.start_server = lambda: False
    tab._launch()
    assert tab._pending_launch is None and "켜지 못했어요" in tab.flash_lbl.text()
    tab.start_server = lambda: True
    tab._launch()
    assert tab._pending_launch == "claude_code"
    tab.server_active = lambda: False
    tab.refresh()
    assert tab._pending_launch is None
    w.close()
