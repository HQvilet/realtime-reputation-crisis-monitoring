"""Unit tests for dynamic brand query generation and parallel ingestion."""

from __future__ import annotations

import json
import threading
import time

from src.ingestion.adapters import SourceAdapter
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
    assert fb_cfg["actor_input"]["searchQueries"] == ["VinFast", "Shopee"]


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


class _SlowAdapter(SourceAdapter):
    def __init__(self, name: str, delay: float, done_event: threading.Event):
        self.name = name
        self.platform = "test"
        self.brand_query = None
        self.delay = delay
        self.done_event = done_event

    def fetch_records(self):
        time.sleep(self.delay)
        self.done_event.set()
        return []


class _DummyPublisher:
    def flush_spool(self):
        return 0

    def publish(self, topic, key, message):
        return True


def test_ingestion_service_runs_sources_in_parallel():
    fast_done = threading.Event()
    slow_done = threading.Event()
    slow = _SlowAdapter("slow", 0.5, slow_done)
    fast = _SlowAdapter("fast", 0.01, fast_done)

    svc = IngestionService(sources=[(slow, 60), (fast, 60)], publisher=_DummyPublisher())
    t = threading.Thread(target=svc.run_forever, daemon=True)
    t.start()
    try:
        # Fast source must finish long before the 0.5s slow source completes.
        assert fast_done.wait(timeout=0.25) is True
        assert slow_done.is_set() is False
    finally:
        svc.stop()
        t.join(timeout=2.0)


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
