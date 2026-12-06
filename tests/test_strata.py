"""Strata 엔진 연결 테스트 (모델·엔진을 실제로 받지 않음)."""

import json
import sys
from pathlib import Path

import pytest

from llamalauncher.app.core import model_library as lib
from llamalauncher.app.core.launchers import FORMAT_LABELS, all_launchers, by_id
from llamalauncher.app.core.launchers import strata as S
from llamalauncher.app.core.launchers.base import CommandStep, LauncherStatus, OpenUrlStep


def _install(home: Path, name="iq3_xxs", model="qwen3.8-flash-next-iq3_xxs") -> Path:
    d = home / ".local" / "share" / "strata" / "install"
    d.mkdir(parents=True, exist_ok=True)
    pack = home / "packs" / name / "model.gguf"
    pack.parent.mkdir(parents=True, exist_ok=True)
    pack.write_bytes(b"x" * 1234)
    cfg = d / f"strata-{name}.json"
    cfg.write_text(json.dumps({"exe": "/x/engine/strata", "args": ["--model", str(pack)], "model_name": model,
                               "port": 8080, "tokenizer": str(home / "packs" / name / "tokenizer")}))
    return cfg


class _Opts:
    host, port, api_key, alias = "127.0.0.1", 8090, "", ""


def test_registered():
    ids = [l.id for l in all_launchers()]
    assert "strata" in ids and ids.index("strata") == ids.index("uzu") + 1
    assert FORMAT_LABELS["strata"]
    l = by_id("strata")
    assert l.formats == ("strata",) and l.model_is_config and not l.model_is_dir


def test_discovers_run_configs(tmp_path):
    cfg = _install(tmp_path)
    (cfg.parent / "strata-broken.json").write_text("{not json")
    (cfg.parent / "other.json").write_text("{}")
    # 설정 파일에 기억된 다른 설치 폴더
    extra = tmp_path / "Strata-src"
    extra.mkdir()
    (extra / "strata-q2_0.json").write_text(json.dumps({"exe": "e", "model_name": "q2"}))
    st = tmp_path / ".config" / "strata"
    st.mkdir(parents=True)
    (st / "settings.json").write_text(json.dumps({"installs": [str(extra), "relative/ignored"]}))
    found = lib.strata_configs(tmp_path)
    assert found == [cfg, extra / "strata-q2_0.json"]

    models = lib.collect(lib.LibrarySources(models_dir=tmp_path / "m", home=tmp_path))
    sm = {m.path: m for m in models if m.source == lib.Source.STRATA}
    m = sm[cfg]
    assert m.fmt == "strata" and not m.is_dir and not m.error
    assert m.display_name == "qwen3.8-flash-next-iq3_xxs" and m.size == 1234
    assert not m.deletable
    assert lib.engine_accepts(("strata",), m) and not lib.engine_accepts(("gguf",), m)


def test_serve_spec(tmp_path):
    cfg = _install(tmp_path)
    l = by_id("strata")
    st = LauncherStatus(installed=True, path=Path("/u/bin/strata"))
    o = _Opts()
    spec = l.serve_spec(st, str(cfg), o)
    assert spec.args == ["serve", "--profile", str(cfg), "--host", "127.0.0.1", "--port", "8090"]
    assert spec.health_path == "/health" and spec.env == {} and spec.model_name == "qwen3.8-flash-next-iq3_xxs"
    o.api_key = "k-123"
    assert l.serve_spec(st, str(cfg), o).env == {"STRATA_API_KEY": "k-123"}
    with pytest.raises(ValueError):
        l.serve_spec(st, str(tmp_path / "model.gguf"), o)


def test_detect(tmp_path, monkeypatch):
    exe = tmp_path / "strata"
    exe.write_text("#!/bin/sh\necho 'strata 0.2.28 (build 0.1.75.2; python 3.12.4 at /x/python)'\n")
    exe.chmod(0o755)
    l = by_id("strata")
    st = l.detect(str(exe))
    assert st.installed and st.version == "0.2.28"
    monkeypatch.setattr(S.StrataLauncher, "_candidates", lambda self: [tmp_path / "nope"])
    assert not l.detect().installed


def test_plans(tmp_path, monkeypatch):
    l = by_id("strata")
    plans = l.install_plans(None)
    cmd = plans[0].steps[0]
    assert isinstance(cmd, CommandStep) and "install.sh" in cmd.args[-1] and 'rm -f "$f"' in cmd.args[-1]
    assert isinstance(plans[1].steps[0], OpenUrlStep)
    assert "install.ps1" in S.install_command("win32")[-1]
    st = LauncherStatus(installed=True, path=Path("/u/bin/strata"))
    assert l.update_plans(None, st)[0].steps[0].args == ["/u/bin/strata", "update"]
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("STRATA_BIN_DIR", str(tmp_path / "bin"))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "strata").symlink_to(tmp_path / "data" / "strata" / "terminal" / "current" / "bin" / "strata")
    paths = [s.path for s in l.uninstall_plans(st)[0].steps]
    assert paths[0] == tmp_path / "data" / "strata" / "terminal"
    if sys.platform != "win32":
        assert paths[1] == tmp_path / "bin" / "strata"
    assert not any("install" == p.name for p in paths)   # 모델 실행 설정·데이터는 지우지 않는다


def test_claude_code_check_ok_on_strata():
    from llamalauncher.app.core.integrations import Context, load_all
    cc = next(i for i in load_all() if i.id == "claude_code")
    ctx = Context(engine_id="strata", engine_name="Strata", context=65536, running=True)
    assert any(c.level == "ok" and "/v1/messages" in c.text for c in cc.check(ctx))


def test_server_tab_selects_strata_config(qapp, tmp_path, monkeypatch):
    from tests.test_manage import _window
    cfg = _install(tmp_path)
    w = _window(qapp, tmp_path, monkeypatch)
    w.models.models = lib.collect(lib.LibrarySources(models_dir=tmp_path / "m", home=tmp_path))
    srv = w.server
    srv.set_engine("strata")
    entries = srv.combo_entries()
    assert [p for _, p, _ in entries] == [str(cfg)]
    srv.select_model_path(str(cfg))
    assert srv.model_path == str(cfg) and srv.model_info is None
    assert "Strata" in srv.model_lbl.text()
    # 다른 엔진으로 바꾸면 선택이 비워진다
    srv.set_engine("mlx")
    assert srv.model_path is None
    srv.set_engine("llamacpp")
    assert all(p != str(cfg) for _, p, _ in srv.combo_entries())
    # 내 모델에서 [실행] → 엔진이 Strata로 바뀐다
    w._run_model(str(cfg))
    assert srv.launcher.id == "strata" and srv.model_path == str(cfg)
    w.close()


def test_startup_skips_model_of_other_format(qapp, tmp_path, monkeypatch):
    """엔진은 uzu(폴더)인데 마지막 모델이 GGUF 파일이어도 시작할 때 안내 창을 띄우지 않는다 (빌드 스모크 테스트가 멈췄던 문제)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    from PySide6.QtWidgets import QMessageBox
    from llamalauncher.app.core.settings import Settings
    from llamalauncher.app.ui.main_window import MainWindow
    monkeypatch.setattr(Settings, "save", lambda self, path=None: None)
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a) or QMessageBox.Ok)
    g = tmp_path / "m.gguf"
    g.write_bytes(b"GGUF")
    d = tmp_path / "mlxdir"
    d.mkdir()
    (d / "config.json").write_text("{}")
    s = Settings(models_dir=str(tmp_path / "models"), show_external_models=False, server_engine="mlx",
                 last_model=str(g), recent_models=[str(g), str(d)])
    w = MainWindow(s)
    assert not shown
    assert w.server.model_path == str(d)
    w.close()
