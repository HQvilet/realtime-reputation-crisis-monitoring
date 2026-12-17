"""Canonical ingestion contracts shared by crawler adapters and Kafka output."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, Mapping


class InvalidRecord(ValueError):
    """Raised when a crawler item cannot be converted to the canonical schema."""


def _first(record: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return default


def _text_field(value: Any, *nested_keys: str) -> str | None:
    """Coerce a scalar or nested dict field (e.g. Facebook pageName/author) to str | None."""
    if value is None or value == "":
        return None
    if isinstance(value, Mapping):
        for key in nested_keys:
            nested = value.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
            if isinstance(nested, (int, float)):
                return str(nested)
        return None
    text = str(value).strip()
    return text or None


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
        raw_str = str(value).strip()
        try:
            parsed = datetime.fromisoformat(raw_str.replace("Z", "+00:00"))
        except ValueError:
            try:
                parsed = parsedate_to_datetime(raw_str)
            except (TypeError, ValueError) as exc:
                raise InvalidRecord(f"Invalid timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _extract_text(raw: Mapping[str, Any]) -> str:
    title = raw.get("title")
    body = _first(raw, "body", "selftext")
    if isinstance(title, str) and title.strip() and isinstance(body, str) and body.strip():
        return f"{title.strip()}\n\n{body.strip()}"
    text = _first(
        raw,
        "text",
        "fullText",
        "full_text",
        "message",
        "content",
        "caption",
        "body",
        "selftext",
        "title",
    )
    if not isinstance(text, str) or not text.strip():
        raise InvalidRecord("Record has no non-empty text/content/title")
    return text.strip()


def _extract_url(raw: Mapping[str, Any]) -> str:
    url = _first(raw, "url", "postUrl", "post_url", "twitterUrl", "link", "canonicalUrl")
    if isinstance(url, str) and url.strip():
        return url.strip()
    permalink = raw.get("permalink")
    if isinstance(permalink, str) and permalink.strip():
        cleaned = permalink.strip()
        return f"https://www.reddit.com{cleaned}" if cleaned.startswith("/") else cleaned
    return ""


def normalize_record(
    raw: Mapping[str, Any], *, source_name: str, platform: str,
    now: datetime | None = None,
) -> Dict[str, Any]:
    """Convert a crawler-specific item to the raw_mentions JSON contract."""
    scraped = now or datetime.now(timezone.utc)
    text = _extract_text(raw)
    url = _extract_url(raw)
    raw_id = _first(raw, "post_id", "id", "postId", "tweetId", "feedbackId", "videoId")
    if raw_id is None:
        identity = url or text
        raw_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    post_id = str(raw_id).strip()
    if not post_id:
        raise InvalidRecord("Record has an empty post id")

    raw_author = raw.get("author")
    author = raw_author if isinstance(raw_author, Mapping) else {}
    user = raw.get("user") if isinstance(raw.get("user"), Mapping) else {}
    author_str = raw_author.strip() if isinstance(raw_author, str) and raw_author.strip() else None

    source_record_id = str(
        _first(raw, "id", "postId", "tweetId", "feedbackId", "videoId", default=post_id)
    )
    followers = _first(
        raw,
        "followers",
        "followersCount",
        "authorFollowers",
        default=_first(
            author,
            "followers",
            "followersCount",
            "followers_count",
            default=_first(user, "followers", "followersCount"),
        ),
    )
    try:
        followers = max(0, int(followers)) if followers is not None else None
    except (TypeError, ValueError):
        followers = None

    verified_raw = _first(
        raw,
        "verified",
        "isVerified",
        "isBlueVerified",
        default=_first(
            author,
            "isVerified",
            "isBlueVerified",
            "verified",
            default=_first(user, "isVerified", "verified"),
        ),
    )

    retweets = _first(raw, "shares", "sharesCount", "retweets", "retweetCount", "numCrossposts")
    quotes = raw.get("quoteCount")
    shares_total = _integer(retweets) + (_integer(quotes) if quotes is not None and raw.get("shares") is None else 0)

    return {
        "post_id": post_id,
        "platform": str(_first(raw, "platform", "sourcePlatform", default=platform)).lower(),
        "url": url,
        "text": text,
        "author_id": _text_field(
            _first(
                raw,
                "author_id",
                "authorId",
                default=_first(
                    author,
                    "id",
                    "userName",
                    "username",
                    default=_first(user, "id", default=author_str),
                ),
            ),
            "id",
            "userName",
            "username",
        ),
        "author_name": _text_field(
            _first(
                raw,
                "author_name",
                "authorName",
                "pageName",
                "username",
                default=_first(
                    author,
                    "name",
                    "userName",
                    "username",
                    default=_first(user, "name", default=author_str),
                ),
            ),
            "name",
            "userName",
            "username",
            "id",
        ),
        "followers": followers,
        "verified": _boolean(verified_raw),
        "likes": _integer(
            _first(raw, "likes", "likesCount", "likeCount", "reactionsCount", "upVotes", "ups", "score")
        ),
        "comments": _integer(
            _first(raw, "comments", "commentsCount", "replyCount", "numberOfComments", "num_comments")
        ),
        "shares": shares_total,
        "lang": str(_first(raw, "lang", "language", default="vi")),
        "created_at": _timestamp(
            _first(raw, "created_at", "createdAt", "publishedAt", "timestamp", "time", "created_utc"),
            scraped,
        ),
        "scraped_at": _timestamp(_first(raw, "scraped_at", "scrapedAt"), scraped),
        "is_truncated": bool(_boolean(_first(raw, "is_truncated", "isTruncated", default=False))),
        "source": {"adapter": source_name, "record_id": source_record_id},
    }


def encode_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
