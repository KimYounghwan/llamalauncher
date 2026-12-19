"""모델 실행 오류(파일 손상) → 다시 받기."""

import json
import tempfile
from pathlib import Path

from PySide6.QtWidgets import QMessageBox

from llamalauncher.app.core import server_log
from llamalauncher.app.core.hf_client import parse_tree


def test_is_model_file_error():
    assert server_log.is_model_file_error(["llama_model_load: error loading model: tensor data is not within the file bounds"])
    assert server_log.is_model_file_error(["gguf_init_from_file: invalid magic characters"])
    # 엔진·메모리 문제는 다시 받아도 소용없다
    assert not server_log.is_model_file_error(["error loading model: unknown model architecture: 'foo'",
                                               "failed to load model"])
    assert not server_log.is_model_file_error(["ggml_metal: out of memory", "failed to load model"])
    assert not server_log.is_model_file_error(["server listening"])


def _setup(qapp, tmp_path, monkeypatch):
    from tests.test_manage import _window
    w = _window(qapp, tmp_path, monkeypatch)
    mdir = Path(w.settings.models_dir)
    d = mdir / "unsloth" / "X-GGUF"
    d.mkdir(parents=True)
    f = d / "X-Q4_K_M.gguf"
    f.write_bytes(b"broken")
    from llamalauncher.app.core.downloader import manifest_path
    manifest_path(mdir).write_text(json.dumps({"models": [
        {"path": str(f), "repo": "unsloth/X-GGUF", "quant": "Q4_K_M", "files": ["X-Q4_K_M.gguf"], "format": "gguf"}]}))
    return w, f


def test_redownload_flow(qapp, tmp_path, monkeypatch):
    from llamalauncher.app.core.downloader import manifest_path
    w, f = _setup(qapp, tmp_path, monkeypatch)
    assert manifest_path(Path(w.settings.models_dir)).exists()
    src = w.redownload_source(str(f))
    assert src["repo"] == "unsloth/X-GGUF" and src["inside"] and src["names"] == {"X-Q4_K_M.gguf"}
    files = parse_tree("unsloth/X-GGUF", [{"type": "file", "path": "X-Q4_K_M.gguf", "size": 6},
                                          {"type": "file", "path": "X-Q8_0.gguf", "size": 9}])
    got = []
    monkeypatch.setattr(w.downloads, "enqueue", lambda m, q, mm, run_after=False: got.append((m.id, q.quant, run_after)) or True)
    w._redownload_files(str(f), src, files)
    assert got == [("unsloth/X-GGUF", "Q4_K_M", True)]
    assert not f.exists()                                   # 손상된 파일은 지우고 새로 받는다
    w.close()


def test_redownload_unknown_source_goes_to_browse(qapp, tmp_path, monkeypatch):
    from tests.test_manage import _window
    w = _window(qapp, tmp_path, monkeypatch)
    lone = tmp_path / "somewhere.gguf"
    lone.write_bytes(b"x")
    assert w.redownload_source(str(lone)) is None
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w._redownload(str(lone))
    assert w.tabs.currentWidget() is w.browse
    w.close()


def test_server_tab_offers_redownload_on_file_error(qapp, tmp_path, monkeypatch):
    from llamalauncher.app.core.server import ServerState
    from tests.test_manage import _window
    w = _window(qapp, tmp_path, monkeypatch)
    srv = w.server
    asked = []
    monkeypatch.setattr(w, "_redownload", lambda p: asked.append(p))
    srv.redownload_requested.disconnect()
    srv.redownload_requested.connect(w._redownload)
    srv.running = {"model_path": "/m/x.gguf"}
    monkeypatch.setattr(srv.controller, "recent_lines", lambda: ["gguf_init_from_file: invalid magic characters"])
    srv._on_state(ServerState.ERROR)
    for _ in range(5):
        qapp.processEvents()
    assert asked == ["/m/x.gguf"] and not srv.redl_btn.isHidden()
    srv._on_state(ServerState.ERROR)                        # 같은 실패로 두 번 묻지 않는다
    for _ in range(5):
        qapp.processEvents()
    assert asked == ["/m/x.gguf"]
    w.close()


# ---------------------------------------------------------------- 다운로드 탭 삭제
# 실제 다운로드 기록·모델을 절대 건드리지 않도록 설정 폴더와 모델 폴더를 모두 임시 폴더로 돌린다.
def _isolated_tab(tmp_path, monkeypatch):
    import llamalauncher.app.ui.downloads_tab as dt
    from llamalauncher.app.core.settings import Settings
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(dt, "config_dir", lambda: tmp_path / "cfg")
    tab = dt.DownloadsTab(Settings(models_dir=str(tmp_path / "models")), lambda: None)
    assert tab.manager.state_path == tmp_path / "cfg" / "downloads.json"
    assert not tab.manager.items                       # 임시 기록에서 시작
    return tab


def _done_item(mgr, mdir: Path, name="Y-Q4_K_M.gguf"):
    from llamalauncher.app.core.downloader import DownloadItem, FileSpec, Status, manifest_path, write_manifest_entry
    assert str(mdir).startswith(tempfile.gettempdir()) or "pytest" in str(mdir)
    d = mdir / "acme" / "Y-GGUF"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(b"model")
    (d / "mmproj-F16.gguf").write_bytes(b"mm")
    item = DownloadItem(repo="acme/Y-GGUF", quant=name, dest_dir=str(d), mmproj="mmproj-F16.gguf",
                        files=[FileSpec(name, 5), FileSpec("mmproj-F16.gguf", 2)], status=Status.DONE, downloaded=7)
    mgr.items[item.id] = item
    write_manifest_entry(item)
    assert manifest_path(mdir).exists()
    return item


def test_manager_delete_removes_files_and_manifest(tmp_path):
    from llamalauncher.app.core.downloader import DownloadManager, read_manifest
    mgr = DownloadManager(tmp_path / "state.json")
    item = _done_item(mgr, tmp_path / "models")
    removed = mgr.delete(item.id)
    assert len(removed) == 2 and item.id not in mgr.items
    assert not (tmp_path / "models" / "acme").exists()        # 빈 폴더도 정리
    assert read_manifest(tmp_path / "models") == []


def test_downloads_tab_delete(qapp, tmp_path, monkeypatch):
    tab = _isolated_tab(tmp_path, monkeypatch)
    mdir = tmp_path / "models"
    a = _done_item(tab.manager, mdir)
    tab._ensure_row(a)
    deleted = []
    tab.files_deleted.connect(deleted.append)
    # 실행 중이면 지우지 않는다
    tab.in_use = lambda p: True
    monkeypatch.setattr(QMessageBox, "information", lambda *x, **k: QMessageBox.Ok)
    assert tab._delete(a.id, ask=False) == [] and a.main_path.exists()
    tab.in_use = lambda p: False
    monkeypatch.setattr(QMessageBox, "question", lambda *x, **k: QMessageBox.No)
    assert tab._delete(a.id) == [] and a.main_path.exists()     # 취소하면 그대로
    monkeypatch.setattr(QMessageBox, "question", lambda *x, **k: QMessageBox.Yes)
    assert tab._delete(a.id) == [str(a.main_path)]
    assert not a.main_path.exists() and deleted == [[str(a.main_path)]] and a.id not in tab._rows
    b = _done_item(tab.manager, mdir, "Z-Q8_0.gguf")
    tab._ensure_row(b)
    assert list(tab.manager.items) == [b.id]               # 지울 대상은 임시로 만든 항목뿐
    tab._delete_all_done()
    assert not b.main_path.exists() and deleted[-1] == [str(b.main_path)]
    tab.shutdown()


def test_web_ui_button_per_engine(qapp, tmp_path, monkeypatch):
    """uzu·Ollama·MLX처럼 브라우저 화면이 없는 엔진은 채팅 테스트 탭으로 보낸다 (uzu는 / 가 404)."""
    from llamalauncher.app.core.launchers import by_id
    from llamalauncher.app.core.server import ServerState
    from tests.test_manage import _window
    assert by_id("llamacpp").web_ui and by_id("koboldcpp").web_ui and by_id("strata").web_ui
    assert not any(by_id(i).web_ui for i in ("uzu", "ollama", "mlx", "vllm"))
    w = _window(qapp, tmp_path, monkeypatch)
    srv = w.server
    srv.running = {"engine": "uzu", "engine_name": "uzu (Mirai)"}
    srv.controller.state = ServerState.RUNNING
    srv._on_state(ServerState.RUNNING)
    assert "채팅 테스트" in srv.open_btn.text() and "웹 UI: 없음" in srv.url_lbl.text()
    opened = []
    monkeypatch.setattr("llamalauncher.app.ui.server_tab.QDesktopServices.openUrl", lambda u: opened.append(u))
    srv.open_btn.click()
    assert w.tabs.currentIndex() == w.chat_index and not opened
    srv.running = {"engine": "llamacpp", "engine_name": "llama.cpp"}
    srv._on_state(ServerState.RUNNING)
    assert "브라우저" in srv.open_btn.text()
    srv.open_btn.click()
    assert opened
    srv.controller.state = ServerState.STOPPED
    w.close()


# ---------------------------------------------------------------- 엔진이 모르는 새 모델 (파일은 멀쩡)
QWEN4_LOG = [
    "llama_model_loader: - kv   0: general.architecture str = qwen4exp",
    "E llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'",
    "E llama_model_load_from_file_impl: failed to load model",
    "E srv    load_model: failed to load model, '/m/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf'",
    "E srv  server_run_i: exiting due to model loading error",
]


def test_new_model_is_not_a_broken_file():
    # 예전에는 'failed to load model'만 보고 손상된 파일이라며 24GB를 지우고 다시 받게 했다
    assert not server_log.is_model_file_error(QWEN4_LOG)
    assert server_log.is_engine_too_old(QWEN4_LOG)
    assert server_log.unknown_model_kind(QWEN4_LOG) == "qwen4"
    hint = server_log.explain_error(QWEN4_LOG)
    assert "업데이트" in hint and "다시 받을 필요는 없어요" in hint
    arch = ["E llama_model_load: error loading model: error loading model architecture: unknown model architecture: 'qwen9'"]
    assert server_log.unknown_model_kind(arch) == "qwen9" and not server_log.is_model_file_error(arch)
    # 진짜 손상은 그대로 다시 받기
    broken = ["gguf_init_from_file: invalid magic characters", "failed to load model"]
    assert server_log.is_model_file_error(broken) and not server_log.is_engine_too_old(broken)


def test_server_tab_offers_engine_update_not_redownload(qapp, tmp_path, monkeypatch):
    from llamalauncher.app.core.server import ServerState
    from tests.test_manage import _window
    w = _window(qapp, tmp_path, monkeypatch)
    srv = w.server
    asked, updates = [], []
    monkeypatch.setattr(w, "_redownload", lambda p: asked.append(p))
    srv.redownload_requested.disconnect()
    srv.redownload_requested.connect(w._redownload)
    srv.update_engine_requested.disconnect()
    srv.update_engine_requested.connect(updates.append)
    srv.running = {"model_path": "/m/q4.gguf", "engine": "llamacpp", "engine_name": "llama.cpp"}
    monkeypatch.setattr(srv.controller, "recent_lines", lambda: QWEN4_LOG)
    srv._on_state(ServerState.ERROR)
    for _ in range(5):
        qapp.processEvents()
    assert asked == [] and srv.redl_btn.isHidden()          # 멀쩡한 파일을 지우고 다시 받게 하지 않는다
    assert not srv.upd_btn.isHidden() and "llama.cpp" in srv.upd_btn.text() and "qwen4" in srv.upd_btn.toolTip()
    srv.upd_btn.click()
    assert updates == ["llamacpp"]
    w.close()


def test_update_engine_runs_update_plan(qapp, tmp_path, monkeypatch):
    from llamalauncher.app.core.launchers.base import LauncherStatus
    from tests.test_manage import _window
    w = _window(qapp, tmp_path, monkeypatch)
    w.launchers.statuses["llamacpp"] = LauncherStatus(installed=True, path=Path("/opt/homebrew/bin/llama-server"))
    ran = []
    monkeypatch.setattr(w.launchers, "run_plan", lambda l, plan, verb: ran.append((l.id, plan.label, verb)))
    monkeypatch.setattr("llamalauncher.app.core.launchers.llamacpp.has_brew", lambda: Path("/opt/homebrew/bin/brew"))
    w._update_engine("llamacpp")
    # Homebrew판은 늦게 나오므로 새 모델 때문이면 GitHub 최신 빌드를 받는다
    assert ran == [("llamacpp", "GitHub 최신 빌드 받기 (Homebrew판보다 새 버전)", "업데이트")]
    assert w.tabs.currentIndex() == w.launchers_index
    w.close()


MUSE_LOG = [
    "I srv    load_model: loading model '/m/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf'",
    "E mtmd_get_memory_usage: error: load_hparams: unknown projector type: muse-glimmer-1.5",
    "E mtmd_init_from_file: error: load_hparams: unknown projector type: muse-glimmer-1.5",
    "E srv    load_model: failed to load multimodal model, '/m/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf'",
    "E srv  server_run_i: exiting due to model loading error",
]


def test_unknown_projector_offers_start_without_mmproj(qapp, tmp_path, monkeypatch):
    from llamalauncher.app.core.server import ServerState
    from tests.test_manage import _window
    assert server_log.is_projector_unknown(MUSE_LOG) and not server_log.is_model_file_error(MUSE_LOG)
    assert not server_log.is_projector_unknown(QWEN4_LOG)
    assert "이미지 기능 없이" in server_log.explain_error(MUSE_LOG)
    w = _window(qapp, tmp_path, monkeypatch)
    srv = w.server
    started = []
    monkeypatch.setattr(srv, "start_server", lambda: started.append(srv.mmproj.text()))
    srv.running = {"model_path": "/m/q5.gguf", "engine": "llamacpp", "engine_name": "llama.cpp"}
    srv.mmproj.setText("/m/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")
    monkeypatch.setattr(srv.controller, "recent_lines", lambda: MUSE_LOG)
    srv._on_state(ServerState.ERROR)
    assert not srv.upd_btn.isHidden() and not srv.nomm_btn.isHidden() and srv.redl_btn.isHidden()
    srv.nomm_btn.click()
    assert started == [""] and srv.nomm_btn.isHidden()
    w.close()


def test_llamacpp_prefers_newer_own_build(tmp_path, monkeypatch):
    from llamalauncher.app.core.launchers import llamacpp
    own_dir = tmp_path / "bin" / "llamacpp"
    own_dir.mkdir(parents=True)
    own = own_dir / "llama-server"
    own.write_text("x")
    brew = tmp_path / "brew" / "llama-server"
    brew.parent.mkdir()
    brew.write_text("x")
    monkeypatch.setattr(llamacpp, "bin_dir", lambda _id: own_dir)
    monkeypatch.setattr(llamacpp.shutil, "which", lambda name: str(brew))
    builds = {str(brew): "version: 1.2.0 (build 13368, commit 7b923e60a)", str(own): "version: 1.2.0-dev (build 13526, commit x)"}
    l = llamacpp.LlamaCppLauncher(runner=lambda cmd: builds.get(cmd[0], "") if cmd[-1] == "--version" else "")
    assert l.detect().path == own
    builds[str(own)] = "version: 1.1.0 (build 13000, commit y)"
    assert l.detect().path == brew      # 오래된 직접 받은 빌드가 더 새 Homebrew판을 가리지 않는다
