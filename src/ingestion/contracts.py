"""Canonical ingestion contracts shared by crawler adapters and Kafka output."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, Mapping


class InvalidRecord(ValueError):
    """Raised when a crawler item cannot be converted to the canonical schema."""


def _first(record: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return default


def _integer(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value)) if value is not None else default
    except (TypeError, ValueError):
        return default


def _boolean(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "verified"}:
        return True
    if normalized in {"false", "0", "no", "unverified"}:
        return False
    return None


def _timestamp(value: Any, fallback: datetime) -> str:
    if value is None or value == "":
        return fallback.isoformat().replace("+00:00", "Z")
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError as exc:
            raise InvalidRecord(f"Invalid timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_record(
    raw: Mapping[str, Any], *, source_name: str, platform: str,
    brand_query: str | None = None, now: datetime | None = None,
) -> Dict[str, Any]:
    """Convert a crawler-specific item to the raw_mentions JSON contract."""
    scraped = now or datetime.now(timezone.utc)
    text = _first(raw, "text", "fullText", "full_text", "content", "caption", "title")
    if not isinstance(text, str) or not text.strip():
        raise InvalidRecord("Record has no non-empty text/content/title")

    url = _first(raw, "url", "postUrl", "post_url", "link", "canonicalUrl", default="")
    raw_id = _first(raw, "post_id", "id", "postId", "tweetId", "videoId")
    if raw_id is None:
        identity = str(url).strip() or text.strip()
        raw_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    post_id = str(raw_id).strip()
    if not post_id:
        raise InvalidRecord("Record has an empty post id")

    author = raw.get("author") if isinstance(raw.get("author"), Mapping) else {}
    source_record_id = str(_first(raw, "id", "postId", "tweetId", "videoId", default=post_id))
    followers = _first(raw, "followers", "followersCount", "authorFollowers", default=None)
    try:
        followers = max(0, int(followers)) if followers is not None else None
    except (TypeError, ValueError):
        followers = None

    return {
        "post_id": post_id,
        "platform": str(_first(raw, "platform", "sourcePlatform", default=platform)).lower(),
        "url": str(url),
        "text": text.strip(),
        "author_id": _first(raw, "author_id", "authorId", default=_first(author, "id", "userName")),
        "author_name": _first(raw, "author_name", "authorName", "username", default=_first(author, "name", "userName")),
        "followers": followers,
        "verified": _boolean(_first(raw, "verified", "isVerified", default=author.get("isVerified"))),
        "likes": _integer(_first(raw, "likes", "likesCount", "likeCount")),
        "comments": _integer(_first(raw, "comments", "commentsCount", "replyCount")),
        "shares": _integer(_first(raw, "shares", "sharesCount", "retweets", "retweetCount")),
        "brand_query": brand_query if brand_query is not None else _first(raw, "brand_query", "brandQuery", default=""),
        "lang": str(_first(raw, "lang", "language", default="vi")),
        "created_at": _timestamp(_first(raw, "created_at", "createdAt", "publishedAt", "timestamp"), scraped),
        "scraped_at": _timestamp(_first(raw, "scraped_at", "scrapedAt"), scraped),
        "is_truncated": bool(_boolean(_first(raw, "is_truncated", "isTruncated", default=False))),
        "source": {"adapter": source_name, "record_id": source_record_id},
    }


def encode_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
