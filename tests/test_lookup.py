"""허깅페이스 모델 직접 입력: 정보·적합도·번역·받고 바로 실행."""

import time

import pytest

from llamalauncher.app.core import translate as T
from llamalauncher.app.core.hf_client import (
    HFModel, QuantFile, detect_format, hint_matches, parse_repo_ref, parse_tree,
)


@pytest.mark.parametrize("text,repo,hint", [
    ("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", ""),
    ("  https://huggingface.co/unsloth/Qwen3-8B-GGUF/  ", "unsloth/Qwen3-8B-GGUF", ""),
    ("https://huggingface.co/unsloth/Qwen3-8B-GGUF/blob/main/Qwen3-8B-Q4_K_M.gguf", "unsloth/Qwen3-8B-GGUF",
     "Qwen3-8B-Q4_K_M.gguf"),
    ("https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/main", "unsloth/Qwen3-8B-GGUF", ""),
    ("hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M", "unsloth/Qwen3-8B-GGUF", "Q4_K_M"),
    ("huggingface.co/mlx-community/Qwen3-4B-4bit?library=mlx", "mlx-community/Qwen3-4B-4bit", ""),
])
def test_parse_repo_ref(text, repo, hint):
    assert parse_repo_ref(text) == (repo, hint)


@pytest.mark.parametrize("bad", ["", "qwen", "https://huggingface.co/", "a b/c"])
def test_parse_repo_ref_rejects(bad):
    with pytest.raises(ValueError):
        parse_repo_ref(bad)


def test_detect_format_and_hint():
    assert detect_format(HFModel(id="AtomicChat/X-GGUF", tags=["gguf"])) == "gguf"
    assert detect_format(HFModel(id="mlx-community/X-4bit", tags=["mlx"])) == "mlx"
    assert detect_format(HFModel(id="trymirai/x")) == "uzu"
    assert detect_format(HFModel(id="Qwen/Qwen3-8B", tags=["safetensors"])) == "safetensors"
    q = QuantFile("Q4_K_M", ["sub/Qwen3-8B-Q4_K_M.gguf"], 1)
    assert hint_matches(q, "Qwen3-8B-Q4_K_M.gguf") and hint_matches(q, "q4_k_m") and not hint_matches(q, "Q8_0")


def test_safetensors_param_count():
    m = HFModel.from_api({"id": "Qwen/Qwen3-8B", "safetensors": {"total": 8_190_000_000}})
    assert round(m.params_b, 1) == 8.2


def test_lora_gguf_not_listed_as_model():
    entries = [{"type": "file", "path": p, "size": 10} for p in
               ("X-Q4_K_M.gguf", "X-Uncensored-LoRA.gguf", "imatrix.gguf", "mmproj-F16.gguf")]
    files = parse_tree("a/X-GGUF", entries)
    assert [q.quant for q in files.quants] == ["Q4_K_M"] and len(files.mmproj) == 1


def test_translate(tmp_path):
    assert T.is_mostly_korean("한국어 설명입니다 GGUF") and not T.is_mostly_korean("An English model card")
    assert T.translate_ko("이미 한국어예요") == "이미 한국어예요"
    assert T.parse_google([[["안녕 ", "Hello ", None], ["세상", "world", None]], None, "en"]) == "안녕 세상"

    class R:
        status_code = 200
        def json(self):
            return [[["번역됨", "x", None]], None, "en"]

    class S:
        calls = 0
        def get(self, url, params=None, timeout=None, headers=None):
            S.calls += 1
            assert params["tl"] == "ko" and params["q"].strip() == "Hello model"
            return R()

    assert T.translate_ko("Hello model", session=S(), cache_dir=tmp_path) == "번역됨"
    assert T.translate_ko("Hello model", session=S(), cache_dir=tmp_path) == "번역됨"
    assert S.calls == 1   # 두 번째는 캐시

    class Bad:
        def get(self, *a, **k):
            import requests
            raise requests.ConnectionError("offline")
    assert T.translate_ko("Another text", session=Bad()) == ""


class _FakeClient:
    def __init__(self, catalog):
        self.catalog = catalog
        self.cache_dir = None

    def search(self, **kw):
        return []

    def model_info(self, repo, use_cache=True):
        return HFModel(id=repo, tags=["gguf"], params=600_000_000, context_length=32768, pipeline="text-generation")

    def list_files(self, repo, use_cache=True, fmt="gguf"):
        return parse_tree(repo, [{"type": "file", "path": f"X-{q}.gguf", "size": s}
                                 for q, s in (("Q4_K_M", 400_000_000), ("Q8_0", 640_000_000))])

    def readme_summary(self, repo):
        return "A small test model."


def _wait(qapp, cond, t=10):
    end = time.time() + t
    while time.time() < end and not cond():
        qapp.processEvents()
        time.sleep(0.02)
    return cond()


def test_browse_lookup_flow(qapp, tmp_path, monkeypatch):
    from llamalauncher.app.core.hf_client import Catalog
    from llamalauncher.app.core.settings import Settings
    from llamalauncher.app.ui.browse_tab import BrowseTab
    monkeypatch.setattr(T, "translate_ko", lambda text, **k: "작은 테스트 모델이에요.")
    s = Settings(models_dir=str(tmp_path))
    tab = BrowseTab(s, _FakeClient(Catalog.load()), lambda: None)
    tab.set_format_options([("gguf", "GGUF")])
    from tests.test_stage5 import system
    tab.system = system()
    emitted, runs = [], []
    tab.download_requested.connect(lambda m, q, mm: emitted.append((m.id, q.quant)))
    tab.run_requested.connect(runs.append)

    tab.repo_edit.setText("hf.co/AtomicChat/X-GGUF:Q8_0")
    tab.lookup()
    assert _wait(qapp, lambda: tab.files is not None and tab.f_table.rowCount() == 2)
    assert "AtomicChat/X-GGUF" in tab.lookup_lbl.text()
    assert tab._selected_quant().quant == "Q8_0"            # 입력의 양자화가 선택됨
    assert "이 컴퓨터" in tab.d_fit.text() and "쾌적" in tab.d_fit.text()
    assert "텍스트 생성" in tab.d_meta.text()
    assert _wait(qapp, lambda: "작은 테스트 모델" in tab.d_summary.toPlainText())
    tab.ko_cb.setChecked(False)
    assert tab.d_summary.toPlainText() == "A small test model."
    tab._download_selected()
    assert emitted == [("AtomicChat/X-GGUF", "Q8_0")]
    # 이미 받은 파일이면 [▶ 받은 파일 실행]
    tab.local_path_for = lambda repo, q: str(tmp_path / "X-Q8_0.gguf")
    tab._update_download_btn()
    assert not tab.run_btn.isHidden()
    tab._run_local()
    assert runs == [str(tmp_path / "X-Q8_0.gguf")]
    # 잘못된 입력
    tab.repo_edit.setText("qwen")
    tab.lookup()
    assert "제작자/모델이름" in tab.lookup_lbl.text()


def test_downloads_auto_run(qapp, tmp_path, monkeypatch):
    from llamalauncher.app.core.downloader import Status
    from llamalauncher.app.core.settings import Settings
    from llamalauncher.app.ui.downloads_tab import DownloadsTab
    tab = DownloadsTab(Settings(models_dir=str(tmp_path)), lambda: None)
    got = []
    tab.auto_run.connect(got.append)
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")

    class Item:
        id = "1"
        status = Status.DONE
        main_path = f
    tab._auto_run_ids.add("1")
    monkeypatch.setattr(tab, "_flush", lambda: None)
    tab._on_item_updated(Item())
    tab._on_item_updated(Item())
    assert got == [str(f)]
    tab.shutdown()
