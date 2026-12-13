"""구글 드라이브(동기화 폴더)로 모델 저장·가져오기."""

import json
from pathlib import Path

import pytest

from llamalauncher.app.core import drive_sync as ds
from llamalauncher.app.core import model_library as lib
from llamalauncher.app.core.downloader import read_manifest


def _model(root: Path, repo="acme/Y-GGUF", split=True) -> lib.LocalModel:
    d = root / repo
    d.mkdir(parents=True)
    if split:
        for i in (1, 2):
            (d / f"Y-Q4_K_M-0000{i}-of-00002.gguf").write_bytes(bytes([i]) * (3 * 1024 * 1024 + i))
        main = d / "Y-Q4_K_M-00001-of-00002.gguf"
    else:
        main = d / "Y-Q4_K_M.gguf"
        main.write_bytes(b"x" * 1000)
    mm = d / "mmproj-F16.gguf"
    mm.write_bytes(b"m" * 500)
    return lib.LocalModel(path=main, source=lib.Source.DOWNLOAD, repo=repo, quant="Q4_K_M", mmproj=mm)


def test_find_drive_roots_mac(tmp_path):
    md = tmp_path / "Library" / "CloudStorage" / "GoogleDrive-me@example.com" / "내 드라이브"
    md.mkdir(parents=True)
    assert ds.find_drive_roots(tmp_path, "darwin") == [md]
    assert ds.default_folder(tmp_path, "darwin") == md / ds.DEFAULT_SUBDIR
    assert ds.resolve_folder("", tmp_path, "darwin") == md / ds.DEFAULT_SUBDIR
    assert ds.resolve_folder(str(tmp_path / "x"), tmp_path, "darwin") == tmp_path / "x"
    assert ds.find_drive_roots(tmp_path / "none", "darwin") == []


def test_export_then_import_roundtrip(tmp_path):
    m = _model(tmp_path / "models")
    drive = tmp_path / "drive"
    seen = []
    dm = ds.export_model(m, drive, lambda d, t, n: seen.append((d, t)))
    dest = drive / "acme" / "Y-GGUF"
    assert sorted(p.name for p in dest.iterdir()) == sorted(
        ["Y-Q4_K_M-00001-of-00002.gguf", "Y-Q4_K_M-00002-of-00002.gguf", "mmproj-F16.gguf",
         "Y-Q4_K_M-00001-of-00002.gguf" + ds.META_SUFFIX])
    assert seen[-1][0] == seen[-1][1] == dm.size
    meta = json.loads(dm.meta_path.read_text(encoding="utf-8"))
    assert meta["repo"] == "acme/Y-GGUF" and meta["mmproj"] == "mmproj-F16.gguf"
    assert all(len(f["sha256"]) == 64 for f in meta["files"])
    assert (m.path).is_file()   # 원본 그대로

    listed = ds.list_models(drive)
    assert len(listed) == 1 and listed[0].repo == "acme/Y-GGUF" and listed[0].size == dm.size

    other = tmp_path / "other-pc"
    main = ds.import_model(listed[0], other)
    assert main == other / "acme" / "Y-GGUF" / "Y-Q4_K_M-00001-of-00002.gguf"
    assert main.read_bytes() == m.path.read_bytes()
    e = read_manifest(other)[0]
    assert e["repo"] == "acme/Y-GGUF" and e["mmproj"].endswith("mmproj-F16.gguf") and e["from"] == "drive"
    assert ds.local_copy(listed[0], other) == main
    assert (dest / "mmproj-F16.gguf").is_file()   # 드라이브 쪽 파일도 그대로


def test_export_again_skips_same_files(tmp_path, monkeypatch):
    m = _model(tmp_path / "models", split=False)
    drive = tmp_path / "drive"
    ds.export_model(m, drive)
    calls = []
    real = ds._copy
    monkeypatch.setattr(ds, "_copy", lambda *a, **k: (calls.append(a[0].name), real(*a, **k))[1])
    ds.export_model(m, drive)
    assert calls == []
    m.path.write_bytes(b"y" * 1000)   # 같은 크기, 다른 내용 → 다시 복사
    ds.export_model(m, drive)
    assert calls == ["Y-Q4_K_M.gguf"]


def test_import_detects_corruption(tmp_path):
    m = _model(tmp_path / "models", split=False)
    drive = tmp_path / "drive"
    dm = ds.export_model(m, drive)
    (dm.base / "Y-Q4_K_M.gguf").write_bytes(b"z" * 1000)
    with pytest.raises(ds.DriveError, match="SHA-256"):
        ds.import_model(ds.list_models(drive)[0], tmp_path / "pc")
    assert not (tmp_path / "pc" / "acme" / "Y-GGUF" / "Y-Q4_K_M.gguf").exists()
    assert read_manifest(tmp_path / "pc") == []


def test_import_waits_for_missing_files(tmp_path):
    m = _model(tmp_path / "models")
    dm = ds.export_model(m, tmp_path / "drive")
    (dm.base / "Y-Q4_K_M-00002-of-00002.gguf").unlink()   # 아직 동기화 안 된 조각
    listed = ds.list_models(tmp_path / "drive")
    assert listed[0].missing() == ["Y-Q4_K_M-00002-of-00002.gguf"]
    with pytest.raises(ds.DriveError, match="아직 없는"):
        ds.import_model(listed[0], tmp_path / "pc")


def test_cancel_first_export_leaves_nothing(tmp_path):
    m = _model(tmp_path / "models")
    drive = tmp_path / "drive"
    n = {"c": 0}

    def cancelled():
        n["c"] += 1
        return n["c"] > 1     # 첫 조각의 첫 덩어리만 쓰고 멈춤

    with pytest.raises(ds.Cancelled):
        ds.export_model(m, drive, cancelled=cancelled)
    left = [p for p in drive.rglob("*") if p.is_file()]
    assert left == []
    assert m.path.is_file()


def test_loose_gguf_in_drive_listed(tmp_path):
    d = tmp_path / "drive" / "bob" / "Z-GGUF"
    d.mkdir(parents=True)
    (d / "Z-Q8_0.gguf").write_bytes(b"a" * 10)
    (d / "mmproj-Z.gguf").write_bytes(b"b" * 5)
    listed = ds.list_models(tmp_path / "drive")
    assert len(listed) == 1
    dm = listed[0]
    assert dm.meta_path is None and dm.repo == "bob/Z-GGUF" and dm.size == 15 and dm.mmproj == "mmproj-Z.gguf"
    main = ds.import_model(dm, tmp_path / "pc")
    assert main.read_bytes() == b"a" * 10


def test_folder_model_roundtrip(tmp_path):
    md = tmp_path / "models" / "mlx" / "acme__M-4bit"
    md.mkdir(parents=True)
    (md / "config.json").write_text("{}")
    (md / "model.safetensors").write_bytes(b"w" * 100)
    m = lib.LocalModel(path=md, source=lib.Source.DOWNLOAD, repo="acme/M-4bit", fmt="mlx")
    ds.export_model(m, tmp_path / "drive")
    dm = ds.list_models(tmp_path / "drive")[0]
    assert dm.fmt == "mlx" and sorted(f.rel for f in dm.files) == ["acme__M-4bit/config.json",
                                                                   "acme__M-4bit/model.safetensors"]
    main = ds.import_model(dm, tmp_path / "pc")
    assert main == tmp_path / "pc" / "mlx" / "acme__M-4bit" and (main / "model.safetensors").is_file()


def test_ollama_not_supported(tmp_path):
    m = lib.LocalModel(path=tmp_path / "blob", source=lib.Source.OLLAMA)
    with pytest.raises(ds.DriveError):
        ds.export_model(m, tmp_path / "drive")


def test_models_tab_save_and_dialog_import(qapp, tmp_path, monkeypatch):
    import llamalauncher.app.ui.drive_dialog as dd
    import llamalauncher.app.ui.models_tab as mt
    from llamalauncher.app.core.settings import Settings
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    infos = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a[2]))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: infos.append("WARN " + a[2]))
    m = _model(tmp_path / "src")
    drive = tmp_path / "drive"
    s = Settings(models_dir=str(tmp_path / "models"), drive_folder=str(drive), show_external_models=False)
    tab = mt.ModelsTab(s, lambda: None)
    from tests.test_repo_info import _wait
    assert _wait(qapp, lambda: not tab._loading)
    tab.models = [m]
    tab._fill_table()
    tab.table.selectRow(0)
    assert tab.save_drive_btn.isEnabled()
    tab.save_to_drive()
    assert infos and "저장했어요" in infos[-1], infos
    assert (drive / "acme" / "Y-GGUF" / "mmproj-F16.gguf").is_file()

    dlg = dd.DriveDialog(s, lambda: None)
    assert _wait(qapp, lambda: dlg.table.rowCount() == 1)
    dlg.table.selectRow(0)
    got = []
    dlg.imported.connect(got.append)
    dlg._import()
    assert got and Path(got[0]).is_file() and Path(got[0]).parent == tmp_path / "models" / "acme" / "Y-GGUF"
    assert _wait(qapp, lambda: "내 모델에 있음" in (dlg.table.item(0, 4).text() if dlg.table.item(0, 4) else ""))
