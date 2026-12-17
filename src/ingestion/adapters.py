"""Crawler source adapters. Add new crawler integrations by implementing SourceAdapter."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from src.config import settings

logger = logging.getLogger(__name__)

_QUOTA_ERROR_MARKERS = (
    "monthly-usage-limit-exceeded",
    "insufficient-credit",
    "platform-feature-disabled",
    "usage limit",
    "exceeded",
    "credit",
    "balance",
    "not-rented",
)


class ApifyQuotaExhaustedError(RuntimeError):
    """Raised when all configured Apify API tokens are exhausted or rate-limited."""


class ApifyTokenPool:
    """Thread-safe pool of Apify API tokens with automatic rotation on exhaustion."""

    def __init__(
        self,
        tokens: Sequence[str],
        *,
        rate_limit_cooldown_seconds: int = 300,
        webhook_url: str | None = None,
        exhausted_alert_interval_seconds: int = 1800,
    ):
        cleaned = tuple(dict.fromkeys(t.strip() for t in tokens if t and t.strip()))
        if not cleaned:
            raise ValueError("At least one Apify API token is required")
        self._tokens = cleaned
        self._rate_limit_cooldown_seconds = max(1, int(rate_limit_cooldown_seconds))
        self._webhook_url = webhook_url
        self._exhausted_alert_interval_seconds = max(60, int(exhausted_alert_interval_seconds))
        self._lock = threading.Lock()
        self._index = 0
        self._exhausted: dict[str, str] = {}
        self._cooldown_until: dict[str, float] = {}
        self._last_exhausted_alert_at: float | None = None

    def __len__(self) -> int:
        return len(self._tokens)

    def acquire(self) -> str:
        """Return the next usable token, or raise ApifyQuotaExhaustedError."""
        with self._lock:
            now = time.monotonic()
            total = len(self._tokens)
            for offset in range(total):
                idx = (self._index + offset) % total
                token = self._tokens[idx]
                if token in self._exhausted:
                    continue
                until = self._cooldown_until.get(token, 0.0)
                if now < until:
                    continue
                self._cooldown_until.pop(token, None)
                self._index = idx
                return token
        self._notify_all_exhausted()
        raise ApifyQuotaExhaustedError(
            "All Apify API tokens are exhausted or in rate-limit cooldown"
        )

    def mark_exhausted(self, token: str, reason: str) -> None:
        with self._lock:
            self._exhausted[token] = reason
            self._advance_from(token)
            masked = f"...{token[-4:]}" if len(token) > 4 else "***"
            logger.warning("Apify token %s marked exhausted (%s); rotating", masked, reason)

    def mark_cooldown(self, token: str, reason: str, seconds: int | None = None) -> None:
        delay = self._rate_limit_cooldown_seconds if seconds is None else max(1, int(seconds))
        with self._lock:
            self._cooldown_until[token] = time.monotonic() + delay
            self._advance_from(token)
            masked = f"...{token[-4:]}" if len(token) > 4 else "***"
            logger.warning(
                "Apify token %s rate-limited (%s); cooling down for %ds",
                masked,
                reason,
                delay,
            )

    def _advance_from(self, token: str) -> None:
        if token in self._tokens:
            idx = self._tokens.index(token)
            if idx == self._index:
                self._index = (idx + 1) % len(self._tokens)

    def _notify_all_exhausted(self) -> None:
        now = time.monotonic()
        with self._lock:
            if (
                self._last_exhausted_alert_at is not None
                and now - self._last_exhausted_alert_at < self._exhausted_alert_interval_seconds
            ):
                return
            self._last_exhausted_alert_at = now
        logger.critical(
            "All %d Apify API tokens are exhausted or rate-limited; ingestion will retry next interval",
            len(self._tokens),
        )
        if self._webhook_url:
            try:
                body = json.dumps(
                    {
                        "event": "apify_tokens_exhausted",
                        "total_tokens": len(self._tokens),
                        "message": "All configured Apify API tokens are exhausted or rate-limited.",
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    self._webhook_url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5):
                    pass
            except Exception:
                logger.exception("Failed to send Apify token exhaustion webhook")


class SourceAdapter(ABC):
    """A configured source returns raw item dictionaries for normalization."""

    name: str
    platform: str

    @abstractmethod
    def fetch_records(self) -> Iterable[Mapping[str, Any]]:
        """Fetch one crawl batch. Raise on source-level failure for scheduler logging."""


class ApifyAdapter(SourceAdapter):
    """Run an Apify Actor and return its default dataset items."""

    def __init__(
        self,
        *,
        name: str,
        actor_id: str,
        platform: str,
        token: str | None = None,
        token_pool: ApifyTokenPool | None = None,
        actor_input: Mapping[str, Any] | None = None,
        split_queries: bool = False,
        wait_for_finish_seconds: int = 300,
        request_timeout_seconds: int = 330,
    ):
        if token_pool is not None:
            self.token_pool = token_pool
        elif token:
            self.token_pool = ApifyTokenPool(
                [token],
                rate_limit_cooldown_seconds=settings.apify_rate_limit_cooldown_seconds,
                webhook_url=settings.alert_webhook_url,
            )
        else:
            raise ValueError("APIFY_API_TOKEN or APIFY_API_TOKENS is required for Apify sources")
        self.name = name
        self.actor_id = actor_id
        self.platform = platform
        self.actor_input = dict(actor_input or {})
        self.split_queries = bool(split_queries)
        self.wait_for_finish_seconds = max(0, min(wait_for_finish_seconds, 300))
        self.request_timeout_seconds = max(1, request_timeout_seconds)

    def _request_json(self, url: str, *, body: bytes | None = None) -> Any:
        attempts = len(self.token_pool)
        for _ in range(attempts):
            token = self.token_pool.acquire()
            headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
            if body is not None:
                headers["Content-Type"] = "application/json"
            request = Request(
                url,
                data=body,
                headers=headers,
                method="POST" if body is not None else "GET",
            )
            try:
                with urlopen(request, timeout=self.request_timeout_seconds) as response:
                    return json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                lowered = detail.lower()
                if exc.code in {401, 402}:
                    self.token_pool.mark_exhausted(token, f"HTTP {exc.code}")
                    continue
                if exc.code == 403 and any(m in lowered for m in _QUOTA_ERROR_MARKERS):
                    self.token_pool.mark_exhausted(token, f"HTTP 403 quota/permission")
                    continue
                if exc.code == 429:
                    self.token_pool.mark_cooldown(token, "HTTP 429 rate limit")
                    continue
                raise RuntimeError(f"Apify API returned HTTP {exc.code}: {detail}") from exc
            except (URLError, TimeoutError) as exc:
                raise RuntimeError(f"Apify API request failed: {exc}") from exc
        raise ApifyQuotaExhaustedError(
            "All Apify API tokens failed due to quota or rate-limit errors"
        )

    _QUERY_LIST_FIELDS = ("categories", "searchQueries", "searchTerms", "searches", "queries")

    def _run_actor_once(self, actor_input: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
        actor_path = quote(self.actor_id, safe="")
        run_url = (
            f"https://api.apify.com/v2/acts/{actor_path}/runs?"
            + urlencode({"waitForFinish": self.wait_for_finish_seconds})
        )
        logger.info(
            "[%s] Starting Apify actor=%s platform=%s input=%s",
            self.name,
            self.actor_id,
            self.platform,
            json.dumps(dict(actor_input), ensure_ascii=False),
        )
        run = self._request_json(run_url, body=json.dumps(dict(actor_input)).encode("utf-8"))
        run_data = run.get("data", {})
        run_id = run_data.get("id")
        status = run_data.get("status")
        dataset_id = run_data.get("defaultDatasetId")
        logger.info(
            "[%s] Apify run finished: run_id=%s status=%s dataset_id=%s",
            self.name,
            run_id,
            status,
            dataset_id,
        )
        if status != "SUCCEEDED":
            raise RuntimeError(f"Apify Actor {self.actor_id} ended with status {status!r}")
        if not dataset_id:
            return []

        offset = 0
        page_size = 1000
        while True:
            query = urlencode({"format": "json", "clean": "true", "limit": page_size, "offset": offset})
            items_url = f"https://api.apify.com/v2/datasets/{quote(str(dataset_id), safe='')}/items?{query}"
            items = self._request_json(items_url)
            if not isinstance(items, list):
                raise RuntimeError("Apify dataset response was not a JSON array")
            logger.info(
                "[%s] Fetched %d items from Apify dataset=%s (offset=%d)",
                self.name,
                len(items),
                dataset_id,
                offset,
            )
            for item in items:
                if (
                    isinstance(item, Mapping)
                    and item.get("error")
                    and not any(item.get(k) for k in ("text", "message", "content", "title", "url", "postUrl"))
                ):
                    logger.warning(
                        "[%s] Apify actor returned error item: error=%s description=%s",
                        self.name,
                        item.get("error"),
                        item.get("errorDescription") or "-",
                    )
                    continue
                yield item
            offset += len(items)
            if len(items) < page_size:
                break

    def fetch_records(self) -> Iterable[Mapping[str, Any]]:
        if self.split_queries:
            for field in self._QUERY_LIST_FIELDS:
                values = self.actor_input.get(field)
                if isinstance(values, list) and len(values) > 1:
                    total = len(values)
                    for idx, term in enumerate(values, 1):
                        logger.info(
                            "[%s] Querying Apify (%d/%d): %s=%r",
                            self.name,
                            idx,
                            total,
                            field,
                            term,
                        )
                        single_input = dict(self.actor_input)
                        single_input[field] = [term]
                        try:
                            yield from self._run_actor_once(single_input)
                        except ApifyQuotaExhaustedError:
                            raise
                        except Exception:
                            logger.exception(
                                "[%s] Apify query %r failed; continuing to next brand",
                                self.name,
                                term,
                            )
                    return

        yield from self._run_actor_once(self.actor_input)


class JsonlFileAdapter(SourceAdapter):
    """Read JSON Lines produced by a local or external crawler."""

    def __init__(self, *, name: str, path: str, platform: str):
        self.name = name
        self.path = Path(path)
        self.platform = platform
        self.offset_path = self.path.with_suffix(self.path.suffix + ".offset.json")

    def fetch_records(self) -> Iterable[Mapping[str, Any]]:
        if not self.path.is_file():
            raise FileNotFoundError(f"JSONL source file does not exist: {self.path}")
        stat = self.path.stat()
        offset = 0
        line_number = 0
        if self.offset_path.exists():
            try:
                state = json.loads(self.offset_path.read_text(encoding="utf-8"))
                if state.get("file_id") == f"{stat.st_dev}:{stat.st_ino}" and stat.st_size >= int(state.get("offset", 0)):
                    offset = int(state["offset"])
                    line_number = int(state.get("line_number", 0))
            except (OSError, ValueError, json.JSONDecodeError):
                logger.warning("Ignoring invalid JSONL checkpoint %s", self.offset_path)
        with self.path.open("r", encoding="utf-8") as stream:
            stream.seek(offset)
            while True:
                line = stream.readline()
                if not line:
                    break
                line_number += 1
                if not line.strip():
                    self._save_offset(stream.tell(), line_number, stat)
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    yield {
                        "__ingestion_error__": f"Malformed JSONL at line {line_number}: {exc}",
                        "__raw_line__": line.rstrip("\r\n"),
                        "id": f"line-{line_number}",
                    }
                    self._save_offset(stream.tell(), line_number, stat)
                    continue
                if isinstance(item, dict):
                    yield item
                else:
                    yield {
                        "__ingestion_error__": f"JSONL item at line {line_number} is not an object",
                        "__raw_line__": line.rstrip("\r\n"),
                        "id": f"line-{line_number}",
                    }
                self._save_offset(stream.tell(), line_number, stat)

    def _save_offset(self, offset: int, line_number: int, stat: os.stat_result) -> None:
        # A direct write avoids Windows rename failures when antivirus or another
        # process briefly holds the destination. A torn checkpoint is detected as
        # invalid JSON on the next start, which safely replays records (at-least-once).
        state = json.dumps({
                "file_id": f"{stat.st_dev}:{stat.st_ino}",
                "offset": offset,
                "line_number": line_number,
            })
        with self.offset_path.open("w", encoding="utf-8") as checkpoint:
            checkpoint.write(state)
            checkpoint.flush()
            os.fsync(checkpoint.fileno())


class RedditJsonAdapter(SourceAdapter):
    """Fetch public Reddit posts via Reddit .json with automatic Arctic Shift fallback."""

    def __init__(
        self,
        *,
        name: str,
        platform: str = "reddit",
        subreddits: Sequence[str] = (),
        queries: Sequence[str] = (),
        sort: str = "new",
        limit: int = 25,
        backend: str = "auto",
        user_agent: str = "Mozilla/5.0 (compatible; reputation-monitor/1.0)",
        request_timeout_seconds: int = 30,
    ):
        cleaned_subs = [str(s).strip().lstrip("r/").strip("/") for s in subreddits if str(s).strip()]
        cleaned_queries = [str(q).strip() for q in queries if str(q).strip()]
        if not cleaned_subs and not cleaned_queries:
            raise ValueError("RedditJsonAdapter requires at least one subreddit or query")

        self.name = name
        self.platform = platform or "reddit"
        self.subreddits = tuple(cleaned_subs)
        self.queries = tuple(cleaned_queries)
        self.sort = sort or "new"
        self.limit = max(1, min(int(limit), 100))
        self.backend = backend.lower().strip()
        self.user_agent = user_agent
        self.request_timeout_seconds = max(1, int(request_timeout_seconds))

    def _get_json(self, url: str) -> Any:
        request = Request(
            url,
            headers={"Accept": "application/json", "User-Agent": self.user_agent},
            method="GET",
        )
        with urlopen(request, timeout=self.request_timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    def _fetch_reddit_listing(self, url: str) -> list[Mapping[str, Any]]:
        payload = self._get_json(url)
        children = payload.get("data", {}).get("children", [])
        if not isinstance(children, list):
            return []
        return [
            child["data"]
            for child in children
            if isinstance(child, Mapping) and isinstance(child.get("data"), Mapping)
        ]

    def _fetch_arctic_shift(self, *, subreddit: str | None = None, title: str | None = None) -> list[Mapping[str, Any]]:
        params: dict[str, Any] = {"limit": self.limit, "sort": "desc"}
        if subreddit:
            params["subreddit"] = subreddit
        if title:
            params["title"] = title
            if not subreddit:
                params["subreddit"] = "VietNam"
        url = f"https://arctic-shift.photon-reddit.com/api/posts/search?{urlencode(params)}"
        try:
            payload = self._get_json(url)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Arctic Shift returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"Arctic Shift request failed: {exc}") from exc
        data = payload.get("data", [])
        return [item for item in data if isinstance(item, Mapping)] if isinstance(data, list) else []

    def fetch_records(self) -> Iterable[Mapping[str, Any]]:
        seen_ids: set[str] = set()
        items: list[Mapping[str, Any]] = []

        if self.backend == "arctic_shift":
            items = self._fetch_all_arctic_shift()
        else:
            try:
                for sub in self.subreddits:
                    params = urlencode({"limit": self.limit, "raw_json": 1})
                    url = f"https://www.reddit.com/r/{quote(sub, safe='')}/{quote(self.sort, safe='')}.json?{params}"
                    items.extend(self._fetch_reddit_listing(url))
                for q in self.queries:
                    params = urlencode({"q": q, "sort": self.sort, "limit": self.limit, "raw_json": 1})
                    url = f"https://www.reddit.com/search.json?{params}"
                    items.extend(self._fetch_reddit_listing(url))
            except HTTPError as exc:
                if self.backend == "auto" and exc.code in {403, 429}:
                    logger.warning(
                        "Reddit .json returned HTTP %s; falling back to Arctic Shift API",
                        exc.code,
                    )
                    items = self._fetch_all_arctic_shift()
                else:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                    raise RuntimeError(f"Reddit JSON returned HTTP {exc.code}: {detail}") from exc
            except (URLError, TimeoutError) as exc:
                raise RuntimeError(f"Reddit JSON request failed: {exc}") from exc

        for item in items:
            post_id = str(item.get("name") or item.get("id") or "")
            if post_id and post_id in seen_ids:
                continue
            if post_id:
                seen_ids.add(post_id)
            yield item

    def _fetch_all_arctic_shift(self) -> list[Mapping[str, Any]]:
        results: list[Mapping[str, Any]] = []
        subs = self.subreddits or ("VietNam",)
        for sub in subs:
            try:
                results.extend(self._fetch_arctic_shift(subreddit=sub))
            except RuntimeError as exc:
                logger.warning("Arctic Shift subreddit=%s failed: %s", sub, exc)
        for q in self.queries:
            for sub in subs:
                try:
                    results.extend(self._fetch_arctic_shift(subreddit=sub, title=q))
                except RuntimeError as exc:
                    logger.warning("Arctic Shift subreddit=%s title=%s failed: %s", sub, q, exc)
        return results


def build_adapter(
    config: Mapping[str, Any],
    *,
    apify_token: str | None = None,
    apify_token_pool: ApifyTokenPool | None = None,
) -> SourceAdapter:
    """Create an adapter from a source configuration object."""
    adapter_type = str(config.get("type", "")).lower()
    common = {
        "name": str(config["name"]),
        "platform": str(config.get("platform", "unknown")),
    }
    if adapter_type == "apify":
        return ApifyAdapter(
            **common,
            actor_id=str(config["actor_id"]),
            token=apify_token,
            token_pool=apify_token_pool,
            actor_input=config.get("actor_input", {}),
            split_queries=bool(config.get("split_queries", False)),
            wait_for_finish_seconds=int(config.get("wait_for_finish_seconds", 300)),
            request_timeout_seconds=int(config.get("request_timeout_seconds", 330)),
        )
    if adapter_type == "jsonl":
        return JsonlFileAdapter(**common, path=str(config["path"]))
    if adapter_type == "reddit":
        return RedditJsonAdapter(
            name=str(config["name"]),
            platform=str(config.get("platform", "reddit")),
            subreddits=config.get("subreddits", ()),
            queries=config.get("queries", ()),
            sort=str(config.get("sort", "new")),
            limit=int(config.get("limit", 25)),
            backend=str(config.get("backend", "auto")),
            user_agent=str(
                config.get("user_agent", "Mozilla/5.0 (compatible; reputation-monitor/1.0)")
            ),
            request_timeout_seconds=int(config.get("request_timeout_seconds", 30)),
        )
    raise ValueError(f"Unsupported adapter type {adapter_type!r}; supported: apify, jsonl, reddit")
