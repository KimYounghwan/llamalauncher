"""uzu: 설치된 mirai가 아는 모델만 받게 해서 'Model not found'를 막는다."""

from llamalauncher.app.core.launchers.uzu import build_catalog, checkpoint_keys, parse_table_ids, repo_key

TABLE = """╭────────────────────────────────────────┬──────────────────────────────────────╮
│ Name                                   │ ID                                   │
╞════════════════════════════════════════╪══════════════════════════════════════╡
│ Qwen3.5 0.8B Mirai Medium Quantization │ alibaba:qwen3.5:0.8b:mirai:mirai-m:4 │
├────────────────────────────────────────┼──────────────────────────────────────┤
│ Qwen3.5 0.8B Mirai Large Quantization  │ alibaba:qwen3.5:0.8b:mirai:mirai-l:8 │
╰────────────────────────────────────────┴──────────────────────────────────────╯"""


def test_parse_and_keys():
    ids = parse_table_ids(TABLE)
    assert ids == ["alibaba:qwen3.5:0.8b:mirai:mirai-m:4", "alibaba:qwen3.5:0.8b:mirai:mirai-l:8"]
    assert parse_table_ids("│ LFM2.5 230M │ lfm2.5:230m │") == ["lfm2.5:230m"]
    assert checkpoint_keys("liquidai:lfm2.5:1.2b:instruct:mirai:mirai-l:8")[0] == "lfm2.5-1.2b-instruct-l"
    assert checkpoint_keys("not-a-checkpoint") == []


def test_catalog_matches_hf_repos():
    cat = build_catalog(["alibaba:qwen3.5:0.8b:mirai:mirai-m:4", "vllm-sr:d3-flash:9b:mirai:mirai-m:4",
                         "alibaba:qwen3.8:27b:mirai:mirai-xs:2", "alibaba:qwen3.8:27b:mirai:mirai-s:2"])
    assert cat[repo_key("trymirai/Qwen3.5-0.8B-M")] == "alibaba:qwen3.5:0.8b:mirai:mirai-m:4"
    assert cat[repo_key("trymirai/d3-flash-M")] == "vllm-sr:d3-flash:9b:mirai:mirai-m:4"   # 크기 없는 이름
    assert cat[repo_key("trymirai/Qwen3.8-27B-XS")] == "alibaba:qwen3.8:27b:mirai:mirai-xs:2"
    assert repo_key("trymirai/Flint-S") not in cat
    assert repo_key("trymirai/Qwen3.8-27B-S-6GiB") not in cat


def test_browse_blocks_unknown_uzu_models(qapp, tmp_path):
    from llamalauncher.app.core.hf_client import Catalog, HFModel, RepoFiles, QuantFile
    from llamalauncher.app.core.settings import Settings
    from llamalauncher.app.ui.browse_tab import BrowseTab
    from tests.test_lookup import _FakeClient
    tab = BrowseTab(Settings(models_dir=str(tmp_path)), _FakeClient(Catalog.load()), lambda: None)
    tab.set_format_options([("gguf", "GGUF"), ("uzu", "uzu")])
    tab.fmt = "uzu"
    pulled = []
    tab.uzu_pull_requested.connect(pulled.append)
    models = [HFModel(id="trymirai/Qwen3.5-0.8B-M"), HFModel(id="trymirai/Flint-S")]
    tab._show_results(models)
    tab.set_uzu_catalog({"qwen3.5-0.8b-m": "alibaba:qwen3.5:0.8b:mirai:mirai-m:4"}, "0.7.7")
    texts = [tab.table.item(r, 0).text() for r in range(2)]
    assert "업데이트 필요" not in texts[0] and "업데이트 필요" in texts[1]
    files = RepoFiles("x", [QuantFile("Mirai-M", ["config.json"], 1, kind="uzu")], [], [])
    # 아는 모델: 체크포인트 ID로 받는다
    tab.current, tab.files = models[0], files
    tab._download_recommended()
    assert pulled == ["alibaba:qwen3.5:0.8b:mirai:mirai-m:4"]
    # 모르는 모델: 받기 버튼을 막고 받지 않는다
    tab.current = models[1]
    tab._update_download_btn()
    assert not tab.dl_btn.isEnabled() and not tab.rec_btn.isEnabled()
    tab._download_recommended()
    assert pulled == ["alibaba:qwen3.5:0.8b:mirai:mirai-m:4"]
    # 목록을 못 읽었으면(빈 목록) 막지 않는다
    tab.set_uzu_catalog({}, "0.7.7")
    tab._download_recommended()
    assert pulled[-1] == "trymirai/Flint-S"
