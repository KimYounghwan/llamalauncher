"""모델 관리: 내 모델 탭에서 파일 삭제(여러 개, HF 캐시), 서버 탭 모델 목록 자동 연동."""

import json
import time
from pathlib import Path

from PySide6.QtWidgets import QMessageBox

from llamalauncher.app.core import model_library as lib
from llamalauncher.app.core.downloader import manifest_path
from tests.test_stage4 import make_model
from tests.test_stage5 import _model_dir


def _window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    from llamalauncher.app.core.settings import Settings
    from llamalauncher.app.ui.main_window import MainWindow
    monkeypatch.setattr(Settings, "save", lambda self, path=None: None)
    w = MainWindow(Settings(models_dir=str(tmp_path / "models"), show_external_models=False))
    return w


def _wait(qapp, cond, timeout=15):
    end = time.time() + timeout
    while time.time() < end and not cond():
        qapp.processEvents()
        time.sleep(0.02)
    return cond()


def test_hf_cache_delete_removes_repo(tmp_path):
    hub = tmp_path / "hub"
    snap = _model_dir(hub / "models--a--b" / "snapshots" / "rev1")
    (hub / "models--a--b" / "blobs").mkdir()
    other = _model_dir(hub / "models--c--d" / "snapshots" / "rev1")
    m = lib.LocalModel(path=snap, source=lib.Source.HFCACHE, fmt="mlx")
    assert lib.files_of(m) == [hub / "models--a--b"]
    lib.delete_model(m, tmp_path / "models")
    assert not (hub / "models--a--b").exists() and other.exists()
    # 캐시 구조가 아닌 곳이면 지우지 않는다
    assert not lib.LocalModel(path=other.parent, source=lib.Source.HFCACHE).deletable


def test_engine_accepts_by_format():
    g = lib.LocalModel(path=Path("/x/a.gguf"), source=lib.Source.DOWNLOAD)
    mlx = lib.LocalModel(path=Path("/x/m"), source=lib.Source.DOWNLOAD, fmt="mlx")
    bad = lib.LocalModel(path=Path("/x/b.gguf"), source=lib.Source.DOWNLOAD, error="broken")
    assert lib.engine_accepts(("gguf",), g) and not lib.engine_accepts(("gguf",), mlx)
    assert lib.engine_accepts(("mlx",), mlx) and not lib.engine_accepts(("gguf",), bad)


def test_server_list_follows_library_and_delete(qapp, tmp_path, monkeypatch):
    mdir = tmp_path / "models"
    a = make_model(mdir / "org" / "A-GGUF" / "A-Q4_K_M.gguf")
    b = make_model(mdir / "org" / "B-GGUF" / "B-Q8_0.gguf")
    _model_dir(mdir / "mlx" / "mlx-community__C-4bit")
    manifest_path(mdir).write_text(json.dumps({"models": [
        {"path": str(a), "repo": "org/A-GGUF", "quant": "Q4_K_M"}, {"path": str(b), "repo": "org/B-GGUF"}]}))
    w = _window(qapp, tmp_path, monkeypatch)
    try:
        assert _wait(qapp, lambda: len(w.models.models) == 3)
        # 받은 모델이 서버 탭 목록에 자동으로 보인다 (llama.cpp에는 GGUF만)
        assert _wait(qapp, lambda: w.server.model_combo.count() == 2)
        paths = [w.server.model_combo.itemData(i) for i in range(w.server.model_combo.count())]
        assert set(paths) == {str(a), str(b)}
        assert "Q4_K_M" in w.server.model_combo.itemText(paths.index(str(a)))
        w.server.set_engine("mlx")
        assert [p for _, p, _ in w.server.combo_entries()] == [str(mdir / "mlx" / "mlx-community__C-4bit")]
        w.server.set_engine("llamacpp")

        # 하나 고른 뒤 두 개를 한꺼번에 삭제
        w.server.select_model_path(str(a))
        assert w.server.model_path == str(a)
        monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Yes))
        w.models.table.selectAll()
        w.models._fill_table()  # 백그라운드 새로고침이 와도 여러 개 선택이 유지된다
        sel = w.models.selected_models()
        assert len(sel) == 3 and "3개" in w.models.delete_btn.text()
        w.models._delete()
        assert not a.exists() and not b.exists() and not (mdir / "mlx" / "mlx-community__C-4bit").exists()
        assert _wait(qapp, lambda: w.server.model_combo.count() == 0)
        assert w.server.model_path is None and str(a) not in w.settings.recent_models

        # 새로 받은 모델도 바로 목록에 뜬다
        c = make_model(mdir / "org" / "D-GGUF" / "D-Q4_K_M.gguf")
        w.models.refresh()
        assert _wait(qapp, lambda: w.server.model_combo.count() == 1)
        assert w.server.model_combo.itemData(0) == str(c)
    finally:
        w.downloads.shutdown()


def test_delete_refuses_running_model(qapp, tmp_path, monkeypatch):
    mdir = tmp_path / "models"
    a = make_model(mdir / "org" / "A-GGUF" / "A-Q4_K_M.gguf")
    w = _window(qapp, tmp_path, monkeypatch)
    try:
        assert _wait(qapp, lambda: len(w.models.models) == 1)
        w.models.in_use = lambda p: p == str(a)
        shown = []
        monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *x, **k: shown.append(x[2]) or QMessageBox.Yes))
        w.models.table.selectAll()
        w.models._delete()
        assert a.exists() and "실행 중" in shown[0]
    finally:
        w.downloads.shutdown()


def test_version_in_status_bar_and_about(qapp, tmp_path, monkeypatch):
    from llamalauncher.app import __version__
    from llamalauncher.app.ui.about import AboutDialog, changes_since, load_changelog
    data = load_changelog()
    assert data["versions"][0]["version"] == __version__, "changelog.json에 지금 버전의 추가 기능을 적어 주세요"
    assert [v["version"] for v in changes_since("1.0.0", data)][-1] == "1.0.1"
    assert changes_since(__version__, data) == []
    monkeypatch.setenv("HOME", str(tmp_path))
    from llamalauncher.app.core.settings import Settings
    from llamalauncher.app.ui.main_window import MainWindow
    monkeypatch.setattr(Settings, "save", lambda self, path=None: None)
    w = MainWindow(Settings(models_dir=str(tmp_path / "m"), first_run_done=True, last_seen_version="1.0.0"))
    try:
        assert w.version_lbl.text() == f"라마런처 v{__version__}"
        assert f"v{__version__}" in w.windowTitle()
        assert "업데이트" in w.statusBar().currentMessage() and w.settings.last_seen_version == __version__
        titles = [a.text() for m in w.menuBar().actions() for a in m.menu().actions()]
        assert "앱 소개…" in titles and "✨ 추가된 기능…" in titles
        d = AboutDialog(w, 1)
        assert d.tabs.count() == 2 and d.tabs.currentIndex() == 1
        assert __version__ in d.tabs.widget(1).toPlainText() and "연동" in d.tabs.widget(0).toPlainText()
    finally:
        w.downloads.shutdown()


# ---------------------------------------------------------------- Finder에서 연 앱의 PATH·파이썬 찾기
def test_merged_path_keeps_order_without_duplicates():
    from llamalauncher.app.core.envpath import merged_path
    assert merged_path("/usr/bin:/bin", "/opt/homebrew/bin:/usr/bin", ["/usr/local/bin", "/bin"]) == \
        "/opt/homebrew/bin:/usr/bin:/bin:/usr/local/bin"


def test_find_system_python_prefers_newest_310_plus(monkeypatch, tmp_path):
    """/usr/bin/python3(3.9)만 PATH에 있는 Finder 앱 상황: 다른 위치의 3.12를 골라야 한다."""
    import sys
    from llamalauncher.app.core import installer
    old, new, newer, bleeding = tmp_path / "py39", tmp_path / "py312", tmp_path / "py311", tmp_path / "py315"
    versions = {old: (3, 9), new: (3, 12), newer: (3, 11), bleeding: (3, 15)}
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(installer, "python_candidates", lambda: [old, newer, new])
    monkeypatch.setattr(installer, "python_version", lambda p: versions[p])
    assert installer.find_system_python() == new
    monkeypatch.setattr(installer, "python_candidates", lambda: [old])
    assert installer.find_system_python() is None
    assert "3.9" in installer.python_help() and "3.10 이상" in installer.python_help()


def test_python_candidates_finds_known_locations_with_minimal_path(monkeypatch):
    """실제 이 컴퓨터에서: PATH가 /usr/bin:/bin뿐이어도 Homebrew·python.org 파이썬을 찾는다."""
    from llamalauncher.app.core import installer
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    cands = installer.python_candidates()
    assert cands, "파이썬을 하나도 못 찾음"
    real = [installer.python_version(p) for p in cands]
    if any(v and v >= (3, 10) for v in real):  # 3.10+가 설치된 컴퓨터면 반드시 찾아야 한다
        import sys
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert installer.find_system_python() is not None


def test_login_shell_path_real():
    """실제 로그인 셸에서 PATH를 읽어 온다 (zsh가 $PATH__MARK를 한 변수로 읽던 문제 방지)."""
    import sys
    if sys.platform == "win32":
        return
    from llamalauncher.app.core.envpath import login_shell_path
    p = login_shell_path()
    assert "/usr/bin" in p.split(":")


# ---------------------------------------------------------------- uzu (Mirai) 엔진 — 모델을 받지 않고 확인
def _uzu_model(root, name="alibaba-qwen3.5-0.8b-mirai-mirai-m-4"):
    d = root / ".cache" / "mirai" / "models" / "mirai" / name / "abc123"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"type": "LanguageModelConfig", "token_codec_config": {},
                                               "decoder_config": {"num_layers": 24}, "generation_config": {}}))
    (d / "model.safetensors").write_bytes(b"\0" * 1024)
    return d


def test_uzu_models_in_library_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(lib, "_home", lambda: tmp_path)
    d = _uzu_model(tmp_path)
    # 받는 중(모델 파일 없이 lock만 있는) 폴더는 목록에 안 나온다
    partial = tmp_path / ".cache/mirai/models/mirai/alibaba-qwen3.8-27b-mirai-mirai-m-4/rev"
    partial.mkdir(parents=True)
    (partial / "config.json").write_text("{}")
    (partial / "model.safetensors.lock").write_text("x")
    src = lib.LibrarySources(models_dir=tmp_path / "models", include_external=True, home=tmp_path)
    models = [m for m in lib.collect(src) if m.source == lib.Source.MIRAI]
    assert len(models) == 1
    m = models[0]
    assert m.fmt == "uzu" and m.path == d and m.quant == "Mirai-M 4bit" and m.repo == "qwen3.5-0.8b"
    assert lib.engine_accepts(("uzu",), m) and not lib.engine_accepts(("safetensors",), m)
    assert m.deletable and lib.files_of(m) == [d.parent]
    lib.delete_model(m, tmp_path / "models")
    assert not d.parent.exists() and partial.exists()


def test_uzu_launcher(monkeypatch, tmp_path):
    from llamalauncher.app.core.launchers import by_id, uzu
    from llamalauncher.app.core.launchers.base import GithubReleaseStep, LauncherStatus
    from llamalauncher.app.core.recommender import ServerOptions
    from tests.test_stage5 import system
    l = by_id("uzu")
    monkeypatch.setattr(uzu.sys, "platform", "darwin")
    monkeypatch.setattr(uzu.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(uzu, "macos_major", lambda: 26)
    assert l.availability(system())[0]
    monkeypatch.setattr(uzu, "macos_major", lambda: 15)
    assert "macOS 26" in l.availability(system())[1]
    assert not l.availability(system("intel", "x86_64"))[0]
    names = ["latest.json", "mirai-0.7.7-aarch64-apple-darwin.dmg", "mirai-aarch64-apple-darwin.tar.gz",
             "mirai-x86_64-apple-darwin.tar.gz"]
    assert uzu.pick_cli_asset(names) == ["mirai-aarch64-apple-darwin.tar.gz"]
    step = l.install_plans(system())[0].steps[0]
    assert isinstance(step, GithubReleaseStep) and step.repo == "trymirai/uzu"
    st = LauncherStatus(installed=True, path=tmp_path / "mirai", version="0.7.7")
    d = _uzu_model(tmp_path)
    spec = l.serve_spec(st, str(d), ServerOptions(port=8000, api_key="k"))
    assert spec.args == ["server", "--model", str(d), "--host", spec.host, "--port", "8000"]
    assert spec.health_path == "/v1/models" and any("API 키" in n for n in spec.notes)
    pull = l.pull_plan(st, "trymirai/Qwen3.5-4B-M").steps[0]
    assert pull.args[1:3] == ["--model", "trymirai/Qwen3.5-4B-M"] and "--message" in pull.args


def test_uzu_detect_real_binary_version(tmp_path, monkeypatch):
    """mirai --version 출력('cli 0.7.7')에서 버전을 읽는다 (가짜 실행 파일)."""
    from llamalauncher.app.core.launchers import by_id
    exe = tmp_path / "mirai"
    exe.write_text("#!/bin/sh\necho 'cli 0.7.7'\n")
    exe.chmod(0o755)
    st = by_id("uzu").detect(str(exe))
    assert st.installed and st.version == "0.7.7"


def test_hf_uzu_format():
    from llamalauncher.app.core.hf_client import parse_repo_snapshot, quant_hint, repo_variant_label
    assert repo_variant_label("trymirai/Qwen3.8-27B-M", "uzu") == "Mirai-M"
    assert quant_hint("trymirai/Qwen3.5-4B-L", "uzu") == "Q8_0"
    entries = [{"type": "file", "path": p, "size": s} for p, s in
               [("config.json", 10), ("model.safetensors", 1000), ("tokenizer.json", 5), ("README.md", 3)]]
    f = parse_repo_snapshot("trymirai/Qwen3.5-0.8B-M", entries, "uzu")
    assert f.quants[0].kind == "uzu" and f.quants[0].quant == "Mirai-M" and "README.md" not in f.quants[0].paths
