"""oMLX 런처: 설치 계획, 감지, 서버 실행 명령."""

from pathlib import Path

from llamalauncher.app.core.launchers import all_launchers, by_id
from llamalauncher.app.core.launchers import omlx as om
from llamalauncher.app.core.launchers.base import CommandStep, LauncherStatus, OpenUrlStep
from llamalauncher.app.core.recommender import ServerOptions


def test_registered():
    l = by_id("omlx")
    assert l.name == "oMLX" and l.formats == ("mlx",) and l.model_is_dir and l.platforms == ("darwin",)
    assert [x.id for x in all_launchers()].count("omlx") == 1


def _labels(plans):
    return [(p.label, [s.args if isinstance(s, CommandStep) else s.url for s in p.steps]) for p in plans]


def test_install_plans(monkeypatch):
    l = by_id("omlx")
    monkeypatch.setattr(om, "has_brew", lambda: Path("/opt/homebrew/bin/brew"))
    monkeypatch.setattr(om, "has_metal_compiler", lambda: True)
    monkeypatch.setattr(om, "has_xcode", lambda: True)
    plans = l.install_plans(None)
    assert "전용 커널 포함" in plans[0].label
    assert plans[0].steps[-1].args[-1] == "--with-custom-kernel"
    assert not any("MetalToolchain" in " ".join(s.args) for s in plans[0].steps)
    assert isinstance(plans[1].steps[0], OpenUrlStep)

    monkeypatch.setattr(om, "has_metal_compiler", lambda: False)      # Xcode는 있는데 Metal 도구가 없음
    plans = l.install_plans(None)
    assert any(s.args[:2] == ["xcodebuild", "-downloadComponent"] for s in plans[0].steps)
    assert plans[0].steps[-1].args[-1] == "--with-custom-kernel"

    monkeypatch.setattr(om, "has_xcode", lambda: False)               # Xcode 없음: 앱 먼저, 커널 없는 설치는 마지막
    plans = l.install_plans(None)
    assert isinstance(plans[0].steps[0], OpenUrlStep)
    last = plans[-1].steps[-1].args
    assert "커널 없이" in plans[-1].label and last[:2] == ["/bin/sh", "-c"] and last[2].startswith("echo y |")


def test_serve_spec_links_only_the_chosen_model(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "app_home", lambda: tmp_path / "app")
    lib = tmp_path / "models" / "mlx"
    a, b = lib / "acme__A-4bit", lib / "acme__B-4bit"
    for d in (a, b):
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
    st = LauncherStatus(installed=True, path=Path("/opt/homebrew/bin/omlx"))
    opts = ServerOptions(host="127.0.0.1", port=8123, api_key="", parallel=1)
    spec = by_id("omlx").serve_spec(st, str(a), opts)
    i = spec.args.index("--model-dir")
    mdir = Path(spec.args[i + 1])
    assert spec.args[0] == "serve" and spec.port == 8123 and "--api-key" not in spec.args
    assert [p.name for p in mdir.iterdir()] == ["acme__A-4bit"] and (mdir / "acme__A-4bit").resolve() == a
    assert spec.model_name == "acme__A-4bit" and spec.health_path
    # 다른 모델로 다시 실행하면 그 모델만 보인다 (원래 모델 폴더는 그대로)
    spec2 = by_id("omlx").serve_spec(st, str(b), ServerOptions(host="0.0.0.0", port=8123, api_key="k", parallel=4))
    mdir2 = Path(spec2.args[spec2.args.index("--model-dir") + 1])
    assert [p.name for p in mdir2.iterdir()] == ["acme__B-4bit"]
    assert spec2.args[spec2.args.index("--api-key") + 1] == "k"
    assert spec2.args[spec2.args.index("--max-concurrent-requests") + 1] == "4"
    assert (a / "config.json").is_file() and (b / "config.json").is_file()


def test_detect(tmp_path, monkeypatch):
    exe = tmp_path / "omlx"
    exe.write_text("#!/bin/sh\necho 'omlx 0.8.6rc2'\n")
    exe.chmod(0o755)
    st = by_id("omlx").detect(str(exe))
    assert st.installed and st.version == "0.8.6rc2"
    assert not by_id("omlx").detect(str(tmp_path / "none")).installed


def test_uses_own_base_path(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "app_home", lambda: tmp_path / "app")
    m = tmp_path / "m"
    m.mkdir()
    spec = by_id("omlx").serve_spec(LauncherStatus(installed=True, path=Path("/x/omlx")), str(m),
                                    ServerOptions(host="127.0.0.1", port=8000))
    assert spec.args[spec.args.index("--base-path") + 1] == str(tmp_path / "app" / "omlx")


def test_unsloth_launcher(tmp_path, monkeypatch):
    import sys as _sys
    l = by_id("unsloth")
    assert l.kind == "app" and l.default_port == 8888 and l.brew_cask == "unsloth"
    assert "gguf" in l.formats
    app = tmp_path / "Unsloth.app"
    app.mkdir()
    st = l.detect(str(app))
    assert st.installed and st.path == app
    assert not l.detect(str(tmp_path / "none")).installed
    if _sys.platform == "darwin":
        assert Path("/Applications/Unsloth.app") in l.app_paths()
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    ok, why = l.availability(None)
    assert (not ok and "Apple Silicon" in why) if _sys.platform == "darwin" else ok
