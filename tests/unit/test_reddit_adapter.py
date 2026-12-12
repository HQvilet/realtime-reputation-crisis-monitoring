"""Unit tests for the free RedditJsonAdapter."""

from __future__ import annotations

import json

from src.ingestion.adapters import RedditJsonAdapter, build_adapter
from src.ingestion.contracts import normalize_record


class _FakeResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_reddit_adapter_fetches_subreddit_and_search_with_dedup(monkeypatch):
    requested_urls: list[str] = []

    def fake_urlopen(request, timeout=30):
        requested_urls.append(request.full_url)
        return _FakeResponse(
            {
                "data": {
                    "children": [
                        {
                            "kind": "t3",
                            "data": {
                                "id": "abc123",
                                "name": "t3_abc123",
                                "title": "VinFast update",
                                "selftext": "Chi tiết cập nhật phần mềm",
                                "author": "driver_vn",
                                "created_utc": 1796900000,
                                "ups": 15,
                                "num_comments": 4,
                                "permalink": "/r/VinFastComm/comments/abc123/vinfast_update/",
                            },
                        }
                    ]
                }
            }
        )

    monkeypatch.setattr("src.ingestion.adapters.urlopen", fake_urlopen)

    adapter = build_adapter(
        {
            "name": "reddit-free",
            "type": "reddit",
            "brand_query": "VinFast",
            "subreddits": ["r/VinFastComm"],
            "queries": ["VinFast"],
            "limit": 25,
        }
    )
    assert isinstance(adapter, RedditJsonAdapter)

    items = list(adapter.fetch_records())
    assert len(requested_urls) == 2
    assert "/r/VinFastComm/new.json" in requested_urls[0]
    assert "/search.json" in requested_urls[1]
    # Duplicate t3_abc123 across subreddit & search is deduplicated
    assert len(items) == 1

    normalized = normalize_record(
        items[0],
        source_name=adapter.name,
        platform=adapter.platform,
        brand_query=adapter.brand_query,
    )
    assert normalized["post_id"] == "abc123"
    assert normalized["platform"] == "reddit"
    assert normalized["author_id"] == "driver_vn"
    assert normalized["likes"] == 15
    assert normalized["comments"] == 4
