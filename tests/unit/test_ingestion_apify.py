"""Unit tests for Apify token rotation and Facebook/Twitter/Reddit normalization."""

from __future__ import annotations

import io
import json
from email.message import Message
from urllib.error import HTTPError

import pytest

from src.config.settings import _parse_token_list
from src.ingestion.adapters import ApifyAdapter, ApifyQuotaExhaustedError, ApifyTokenPool
from src.ingestion.contracts import normalize_record
from src.ingestion.service import load_sources


class _FakeResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _http_error(code: int, body: str) -> HTTPError:
    return HTTPError(
        url="https://api.apify.com/v2/acts/test/runs",
        code=code,
        msg="error",
        hdrs=Message(),
        fp=io.BytesIO(body.encode("utf-8")),
    )


def test_parse_token_list_supports_csv_json_and_deduplicates():
    assert _parse_token_list("t2", "t1, t2 , t3") == ("t1", "t2", "t3")
    assert _parse_token_list("t3", '["t1", "t2"]') == ("t1", "t2", "t3")
    assert _parse_token_list("only", None) == ("only",)


def test_apify_adapter_rotates_on_402_403_and_429(monkeypatch):
    seen_auth: list[str] = []

    def fake_urlopen(request, timeout=30):
        auth = request.headers.get("Authorization") or request.get_header("Authorization")
        seen_auth.append(auth)
        if auth == "Bearer tok-1":
            raise _http_error(402, '{"error":{"type":"insufficient-credit"}}')
        if auth == "Bearer tok-2":
            raise _http_error(429, '{"error":{"type":"rate-limit-exceeded"}}')
        if "/runs" in request.full_url:
            return _FakeResponse({"data": {"status": "SUCCEEDED", "defaultDatasetId": "ds-1"}})
        return _FakeResponse([{"id": "p1", "text": "VinFast test"}])

    monkeypatch.setattr("src.ingestion.adapters.urlopen", fake_urlopen)

    pool = ApifyTokenPool(["tok-1", "tok-2", "tok-3"])
    adapter = ApifyAdapter(
        name="fb-test",
        actor_id="apify/facebook-posts-scraper",
        platform="facebook",
        token_pool=pool,
    )
    items = list(adapter.fetch_records())
    assert len(items) == 1
    assert seen_auth[:3] == ["Bearer tok-1", "Bearer tok-2", "Bearer tok-3"]


def test_shared_token_pool_across_sources_skips_exhausted_token(monkeypatch):
    config = json.dumps(
        [
            {"name": "fb", "type": "apify", "actor_id": "apify/facebook-posts-scraper", "platform": "facebook"},
            {"name": "tw", "type": "apify", "actor_id": "apidojo/tweet-scraper", "platform": "twitter"},
        ]
    )
    sources = load_sources(config, apify_tokens=["tok-empty", "tok-good"])
    fb_adapter, _ = sources[0]
    tw_adapter, _ = sources[1]
    assert fb_adapter.token_pool is tw_adapter.token_pool

    used_tokens: list[str] = []

    def fake_urlopen(request, timeout=30):
        auth = request.headers.get("Authorization") or request.get_header("Authorization")
        used_tokens.append(auth)
        if auth == "Bearer tok-empty":
            raise _http_error(403, '{"error":{"type":"monthly-usage-limit-exceeded"}}')
        if "/runs" in request.full_url:
            return _FakeResponse({"data": {"status": "SUCCEEDED", "defaultDatasetId": "ds-2"}})
        return _FakeResponse([])

    monkeypatch.setattr("src.ingestion.adapters.urlopen", fake_urlopen)
    list(fb_adapter.fetch_records())
    list(tw_adapter.fetch_records())
    # tok-empty was tried once by fb, marked exhausted, and skipped by tw
    assert used_tokens.count("Bearer tok-empty") == 1
    assert used_tokens.count("Bearer tok-good") == 4


def test_all_tokens_exhausted_raises_and_sends_webhook(monkeypatch):
    webhook_calls: list[bytes] = []

    def fake_pool_urlopen(request, timeout=5):
        webhook_calls.append(request.data)
        return _FakeResponse({"ok": True})

    monkeypatch.setattr("src.ingestion.adapters.urllib.request.urlopen", fake_pool_urlopen)
    pool = ApifyTokenPool(["tok-1"], webhook_url="https://hooks.example.test/alert")
    pool.mark_exhausted("tok-1", "HTTP 402")
    with pytest.raises(ApifyQuotaExhaustedError):
        pool.acquire()
    assert len(webhook_calls) == 1
    assert b"apify_tokens_exhausted" in webhook_calls[0]


def test_normalize_facebook_post():
    raw = {
        "postId": "fb-12345",
        "postUrl": "https://www.facebook.com/VinFast/posts/12345",
        "text": "VinFast vừa ra mắt mẫu xe mới tại Việt Nam",
        "time": "2026-12-10T08:30:00.000Z",
        "user": {"id": "vf-page", "name": "VinFast Official", "isVerified": True},
        "likes": 120,
        "comments": 35,
        "shares": 14,
    }
    msg = normalize_record(raw, source_name="fb", platform="facebook")
    assert msg["post_id"] == "fb-12345"
    assert msg["platform"] == "facebook"
    assert msg["author_id"] == "vf-page"
    assert msg["author_name"] == "VinFast Official"
    assert msg["verified"] is True
    assert msg["likes"] == 120
    assert msg["comments"] == 35
    assert msg["shares"] == 14
    assert msg["created_at"] == "2026-12-10T08:30:00Z"


def test_normalize_twitter_post_with_rfc2822_and_nested_author():
    raw = {
        "id": "1867000000001",
        "twitterUrl": "https://x.com/user1/status/1867000000001",
        "fullText": "VinFast recall update on battery pack",
        "createdAt": "Thu Dec 10 15:20:00 +0000 2026",
        "lang": "en",
        "retweetCount": 12,
        "quoteCount": 3,
        "replyCount": 7,
        "likeCount": 88,
        "author": {
            "id": "u-99",
            "userName": "auto_analyst",
            "name": "Auto Analyst",
            "followers": 45000,
            "isBlueVerified": True,
        },
    }
    msg = normalize_record(raw, source_name="tw", platform="twitter")
    assert msg["post_id"] == "1867000000001"
    assert msg["platform"] == "twitter"
    assert msg["author_id"] == "u-99"
    assert msg["followers"] == 45000
    assert msg["verified"] is True
    assert msg["shares"] == 15  # 12 retweets + 3 quotes
    assert msg["comments"] == 7
    assert msg["likes"] == 88
    assert msg["created_at"] == "2026-12-10T15:20:00Z"


def test_normalize_reddit_post_with_title_body_and_string_author():
    raw = {
        "id": "t3_abc123",
        "permalink": "/r/VinFastComm/comments/abc123/test_post/",
        "title": "Trải nghiệm dịch vụ hậu mãi",
        "body": "Xe bảo dưỡng khá nhanh nhưng linh kiện chờ hơi lâu.",
        "author": "vietnam_driver",
        "created_utc": 1796900000,
        "upVotes": 42,
        "numberOfComments": 19,
        "numCrossposts": 2,
    }
    msg = normalize_record(raw, source_name="rd", platform="reddit")
    assert msg["post_id"] == "t3_abc123"
    assert msg["platform"] == "reddit"
    assert msg["url"] == "https://www.reddit.com/r/VinFastComm/comments/abc123/test_post/"
    assert "Trải nghiệm dịch vụ hậu mãi" in msg["text"]
    assert "Xe bảo dưỡng khá nhanh" in msg["text"]
    assert msg["author_id"] == "vietnam_driver"
    assert msg["author_name"] == "vietnam_driver"
    assert msg["likes"] == 42
    assert msg["comments"] == 19
    assert msg["shares"] == 2


def test_normalize_facebook_nested_page_name_dict():
    raw = {
        "postId": "1180195301362697",
        "url": "https://www.facebook.com/PlayStationVNOfficial/posts/123",
        "text": "PlayStation Vietnam sự kiện cuối tuần",
        "time": "2026-11-30T07:13:41Z",
        "pageName": {
            "id": "100081167144825",
            "name": "PlayStation Vietnam",
            "profilePic": "https://example.test/pic.png",
        },
        "user": {"id": "100081167144825", "name": "PlayStation Vietnam"},
        "likes": 3475,
        "comments": 8,
        "shares": 22,
    }
    msg = normalize_record(raw, source_name="fb", platform="facebook")
    assert msg["author_id"] == "100081167144825"
    assert msg["author_name"] == "PlayStation Vietnam"
    assert isinstance(msg["author_name"], str)


def test_apify_adapter_split_queries_runs_sequentially_per_brand(monkeypatch):
    sent_inputs = []

    def fake_urlopen(request, timeout=330):
        url = request.full_url
        if "/runs?" in url:
            body = json.loads(request.data.decode("utf-8"))
            sent_inputs.append(body)
            term = body["categories"][0]
            return _FakeResponse({"data": {"status": "SUCCEEDED", "defaultDatasetId": f"ds-{term}"}})
        if "ds-VinFast" in url:
            return _FakeResponse([{"postId": "vf-1", "text": "VinFast test"}])
        if "ds-Shopee" in url:
            return _FakeResponse([{"postId": "sp-1", "text": "Shopee test"}])
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("src.ingestion.adapters.urlopen", fake_urlopen)
    adapter = ApifyAdapter(
        name="fb-split",
        actor_id="apify/facebook-search-scraper",
        platform="facebook",
        token="tok-1",
        split_queries=True,
        actor_input={"categories": ["VinFast", "Shopee"], "resultsLimit": 10},
    )

    items = list(adapter.fetch_records())
    assert [inp["categories"] for inp in sent_inputs] == [["VinFast"], ["Shopee"]]
    assert [item["postId"] for item in items] == ["vf-1", "sp-1"]
