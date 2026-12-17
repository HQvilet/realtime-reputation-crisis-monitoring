"""Unit tests for dynamic brand query generation and parallel ingestion."""

from __future__ import annotations

import json
import threading
import time

from src.ingestion.adapters import SourceAdapter
from src.ingestion.archive import JsonlArchiveWriter
from src.ingestion.brand_queries import apply_brand_queries_to_config, build_brand_queries
from src.ingestion.service import (
    IngestionService,
    load_sources,
    load_sources_from_file,
    resolve_sources_config,
)


def test_build_brand_queries_modes():
    brands = [
        {"canonical_name": "VinFast", "target_languages": ["vi", "en"]},
        {"canonical_name": "Shopee", "target_languages": ["vi"]},
    ]
    names = build_brand_queries(brands, query_mode="brand_name")
    assert names == ["VinFast", "Shopee"]

    crisis = build_brand_queries(brands, query_mode="brand_crisis")
    assert len(crisis) == 3  # VinFast (vi, en) + Shopee (vi)
    assert '"VinFast"' in crisis[0]
    assert "recall" in crisis[1]
    assert '"Shopee"' in crisis[2]


def test_apply_brand_queries_to_reddit_and_apify_configs():
    reddit_cfg = apply_brand_queries_to_config(
        {"name": "rd", "type": "reddit", "queries": ["Existing"]},
        ["VinFast", "Shopee"],
    )
    assert reddit_cfg["queries"] == ["Existing", "VinFast", "Shopee"]

    tw_cfg = apply_brand_queries_to_config(
        {"name": "tw", "type": "apify", "platform": "twitter", "actor_input": {"maxItems": 20}},
        ["VinFast", "Grab"],
    )
    assert tw_cfg["actor_input"]["searchTerms"] == ["VinFast", "Grab"]

    fb_cfg = apply_brand_queries_to_config(
        {"name": "fb", "type": "apify", "platform": "facebook", "actor_input": {"resultsLimit": 30}},
        ["VinFast", "Shopee"],
    )
    assert fb_cfg["actor_input"]["categories"] == ["VinFast", "Shopee"]


def test_load_sources_resolves_dynamic_queries_from_db(monkeypatch):
    from src.storage.repositories import BrandRegistryRepository

    monkeypatch.setattr(
        BrandRegistryRepository,
        "list_active_brands",
        lambda: [
            {"canonical_name": "VinFast", "target_languages": ["vi"]},
            {"canonical_name": "Shopee", "target_languages": ["vi"]},
        ],
    )
    cfg = json.dumps(
        [
            {
                "name": "reddit-dyn",
                "type": "reddit",
                "use_brand_registry": True,
                "query_mode": "brand_name",
            },
            {
                "name": "tw-dyn",
                "type": "apify",
                "actor_id": "apidojo/tweet-scraper",
                "platform": "twitter",
                "use_brand_registry": True,
                "query_mode": "brand_crisis",
            },
        ]
    )
    sources = load_sources(cfg, apify_tokens=["tok-1"])
    rd_adapter, _ = sources[0]
    tw_adapter, _ = sources[1]
    assert rd_adapter.queries == ("VinFast", "Shopee")
    assert len(tw_adapter.actor_input["searchTerms"]) == 2
    assert '"VinFast"' in tw_adapter.actor_input["searchTerms"][0]


class _OrderedAdapter(SourceAdapter):
    def __init__(self, name: str, log: list[str], stop_after: int, svc_ref: list):
        self.name = name
        self.platform = "test"
        self.log = log
        self.stop_after = stop_after
        self.svc_ref = svc_ref

    def fetch_records(self):
        self.log.append(f"start:{self.name}")
        time.sleep(0.01)
        self.log.append(f"end:{self.name}")
        if len(self.log) >= self.stop_after:
            self.svc_ref[0].stop()
        return []


class _DummyPublisher:
    def flush_spool(self):
        return 0

    def publish(self, topic, key, message):
        return True


def test_ingestion_service_runs_sources_sequentially_and_continuously():
    events: list[str] = []
    svc_ref: list[IngestionService] = []
    # 2 sources x 2 events/source x 2 full cycles = 8 events
    first = _OrderedAdapter("first", events, 8, svc_ref)
    second = _OrderedAdapter("second", events, 8, svc_ref)

    svc = IngestionService(sources=[(first, 0), (second, 0)], publisher=_DummyPublisher())
    svc_ref.append(svc)
    svc.run_forever()

    assert events == [
        "start:first",
        "end:first",
        "start:second",
        "end:second",
        "start:first",
        "end:first",
        "start:second",
        "end:second",
    ]


def test_load_sources_from_file_and_skips_disabled(tmp_path):
    cfg_file = tmp_path / "sources.json"
    cfg_file.write_text(
        json.dumps(
            [
                {
                    "name": "enabled-jsonl",
                    "type": "jsonl",
                    "path": "data/samples/news_ingestion_test.jsonl",
                    "platform": "news",
                    "interval_seconds": 60,
                    "enabled": True,
                },
                {
                    "name": "disabled-jsonl",
                    "type": "jsonl",
                    "path": "data/samples/news_ingestion_test.jsonl",
                    "platform": "news",
                    "interval_seconds": 60,
                    "enabled": False,
                },
            ]
        ),
        encoding="utf-8",
    )

    sources = load_sources_from_file(cfg_file)
    assert len(sources) == 1
    assert sources[0][0].name == "enabled-jsonl"


def test_resolve_sources_config_prefers_file_and_falls_back_to_inline(tmp_path):
    cfg_file = tmp_path / "sources.json"
    cfg_file.write_text(
        json.dumps(
            [
                {
                    "name": "from-file",
                    "type": "jsonl",
                    "path": "data/samples/news_ingestion_test.jsonl",
                    "platform": "news",
                    "interval_seconds": 60,
                }
            ]
        ),
        encoding="utf-8",
    )
    inline = json.dumps(
        [
            {
                "name": "from-inline",
                "type": "jsonl",
                "path": "data/samples/news_ingestion_test.jsonl",
                "platform": "news",
                "interval_seconds": 60,
            }
        ]
    )

    from_file = resolve_sources_config(cfg_file, inline)
    assert [a.name for a, _ in from_file] == ["from-file"]

    fallback = resolve_sources_config(tmp_path / "missing.json", inline)
    assert [a.name for a, _ in fallback] == ["from-inline"]


class _StaticAdapter(SourceAdapter):
    def __init__(self, name: str, platform: str, records):
        self.name = name
        self.platform = platform
        self._records = list(records)

    def fetch_records(self):
        return list(self._records)


def test_ingestion_service_archives_crawled_records_in_parallel(tmp_path):
    raw_items = [
        {
            "postId": "fb-1",
            "postUrl": "https://facebook.com/p/1",
            "text": "VinFast VF8 cập nhật phần mềm mới",
            "time": "2026-12-17T04:00:00Z",
            "likes": 12,
        }
    ]
    adapter = _StaticAdapter("facebook-brand-search", "facebook", raw_items)
    archive = JsonlArchiveWriter(tmp_path / "archive", mode="normalized")
    svc = IngestionService(
        sources=[(adapter, 60)],
        publisher=_DummyPublisher(),
        archive=archive,
    )

    stats = svc.run_source_once(adapter)

    assert stats["fetched"] == 1
    assert stats["published"] == 1
    assert stats["archived"] == 1
    files = list((tmp_path / "archive").glob("facebook-brand-search_*.jsonl"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text(encoding="utf-8").strip())
    assert saved["post_id"] == "fb-1"
    assert saved["platform"] == "facebook"
    assert saved["likes"] == 12


def test_jsonl_archive_writer_raw_mode_preserves_original_item(tmp_path):
    writer = JsonlArchiveWriter(tmp_path, mode="raw")
    dest = writer.write(
        "apify-fb",
        normalized={"post_id": "1"},
        raw={"postId": "1", "extraField": "keep-me"},
    )
    saved = json.loads(dest.read_text(encoding="utf-8").strip())
    assert saved == {"postId": "1", "extraField": "keep-me"}
