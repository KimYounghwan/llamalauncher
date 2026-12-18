"""받은 모델을 누르면 허깅페이스 요약 정보, 두 번 누르면 허깅페이스 페이지."""

from llamalauncher.app.core.hf_client import HFModel, summarize_readme
from tests.test_redownload import _done_item


class FakeClient:
    cache_dir = None

    def __init__(self):
        self.calls = []

    def model_info(self, repo):
        self.calls.append(("info", repo))
        return HFModel(id=repo, downloads=12345, likes=67, pipeline="text-generation", license="apache-2.0",
                       base_model="acme/Y", params=8_000_000_000)

    def readme_summary(self, repo):
        self.calls.append(("readme", repo))
        return "Y is a small chat model."


def _wait(qapp, cond, ms=20000):
    from PySide6.QtCore import QElapsedTimer
    t = QElapsedTimer()
    t.start()
    while not cond() and t.elapsed() < ms:
        qapp.processEvents()
    return cond()


def _tab(qapp, tmp_path, monkeypatch, client):
    import llamalauncher.app.ui.downloads_tab as dt
    from llamalauncher.app.core.settings import Settings
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(dt, "config_dir", lambda: tmp_path / "cfg")
    s = Settings(models_dir=str(tmp_path / "models"), hf_translate=False)
    return dt.DownloadsTab(s, lambda: None, client)


def test_meta_line():
    from llamalauncher.app.ui.repo_info import meta_line
    line = meta_line(HFModel(id="a/b", downloads=1_500_000, likes=1200, pipeline="text-generation",
                             base_model="org/base", license="mit", gated=True))
    assert "텍스트 생성(대화)" in line and "1.5M" in line and "1.2K" in line
    assert "https://huggingface.co/org/base" in line and "mit" in line and "🔒" in line


def test_downloads_tab_click_shows_summary(qapp, tmp_path, monkeypatch):
    client = FakeClient()
    tab = _tab(qapp, tmp_path, monkeypatch, client)
    item = _done_item(tab.manager, tmp_path / "models")
    tab._ensure_row(item)
    tab._flush_all()
    assert tab.info.isHidden()
    tab.table.selectRow(0)
    assert not tab.info.isHidden() and tab.info.repo == "acme/Y-GGUF"
    assert "https://huggingface.co/acme/Y-GGUF" in tab.info.title.text()
    assert _wait(qapp, lambda: "small chat model" in tab.info.summary.toPlainText())
    assert _wait(qapp, lambda: "apache-2.0" in tab.info.meta.text())
    assert "8.0B" in tab.info.meta.text()
    # 같은 저장소를 다시 골라도 다시 받지 않는다
    n = len(client.calls)
    tab.table.clearSelection()
    tab.table.selectRow(0)
    assert len(client.calls) == n, client.calls


def test_downloads_tab_double_click_opens_page(qapp, tmp_path, monkeypatch):
    import llamalauncher.app.ui.repo_info as ri
    opened = []
    monkeypatch.setattr(ri.QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    tab = _tab(qapp, tmp_path, monkeypatch, FakeClient())
    item = _done_item(tab.manager, tmp_path / "models")
    tab._ensure_row(item)
    tab._on_double_click(0, 0)
    assert opened == ["https://huggingface.co/acme/Y-GGUF"]
    tab.info.page_btn.click()
    assert opened[-1] == "https://huggingface.co/acme/Y-GGUF"


def test_delete_hides_panel(qapp, tmp_path, monkeypatch):
    tab = _tab(qapp, tmp_path, monkeypatch, FakeClient())
    item = _done_item(tab.manager, tmp_path / "models")
    tab._ensure_row(item)
    tab.table.selectRow(0)
    assert not tab.info.isHidden()
    tab._delete(item.id, ask=False)
    assert tab.info.isHidden()


def test_models_tab_shows_repo_summary(qapp, tmp_path, monkeypatch):
    from llamalauncher.app.core import model_library as lib
    from llamalauncher.app.core.settings import Settings
    from llamalauncher.app.ui.models_tab import ModelsTab
    monkeypatch.setenv("HOME", str(tmp_path))
    s = Settings(models_dir=str(tmp_path / "models"), hf_translate=False, show_external_models=False)
    tab = ModelsTab(s, lambda: None, FakeClient())
    assert _wait(qapp, lambda: not tab._loading)   # 처음 목록 읽기가 끝난 뒤에 바꿔 넣는다
    f = tmp_path / "x.gguf"
    f.write_bytes(b"x")
    tab.models = [lib.LocalModel(path=f, source=lib.Source.DOWNLOAD, repo="acme/Y-GGUF"),
                  lib.LocalModel(path=tmp_path / "z.gguf", source=lib.Source.ADDED)]
    tab._loading = False
    tab._fill_table()
    for r in range(tab.table.rowCount()):
        if tab.table.item(r, 0).toolTip() == str(f):
            tab.table.selectRow(r)
    assert tab.info.repo == "acme/Y-GGUF" and not tab.info.isHidden()
    assert _wait(qapp, lambda: "small chat model" in tab.info.summary.toPlainText())
    for r in range(tab.table.rowCount()):
        if tab.table.item(r, 0).toolTip() != str(f):
            tab.table.selectRow(r)
    assert tab.info.isHidden()        # 저장소를 모르는 파일은 패널을 숨긴다
