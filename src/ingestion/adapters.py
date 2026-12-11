"""Crawler source adapters. Add new crawler integrations by implementing SourceAdapter."""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class SourceAdapter(ABC):
    """A configured source returns raw item dictionaries for normalization."""

    name: str
    platform: str
    brand_query: str | None

    @abstractmethod
    def fetch_records(self) -> Iterable[Mapping[str, Any]]:
        """Fetch one crawl batch. Raise on source-level failure for scheduler logging."""


class ApifyAdapter(SourceAdapter):
    """Run an Apify Actor and return its default dataset items."""

    def __init__(
        self, *, name: str, actor_id: str, token: str, platform: str,
        actor_input: Mapping[str, Any] | None = None, brand_query: str | None = None,
        wait_for_finish_seconds: int = 300, request_timeout_seconds: int = 330,
    ):
        if not token:
            raise ValueError("APIFY_API_TOKEN is required for Apify sources")
        self.name = name
        self.actor_id = actor_id
        self.token = token
        self.platform = platform
        self.actor_input = dict(actor_input or {})
        self.brand_query = brand_query
        self.wait_for_finish_seconds = max(0, min(wait_for_finish_seconds, 300))
        self.request_timeout_seconds = max(1, request_timeout_seconds)

    def _request_json(self, url: str, *, body: bytes | None = None) -> Any:
        headers = {"Accept": "application/json", "Authorization": f"Bearer {self.token}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = Request(url, data=body, headers=headers, method="POST" if body is not None else "GET")
        try:
            with urlopen(request, timeout=self.request_timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Apify API returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"Apify API request failed: {exc}") from exc

    def fetch_records(self) -> Iterable[Mapping[str, Any]]:
        actor_path = quote(self.actor_id, safe="")
        run_url = (
            f"https://api.apify.com/v2/acts/{actor_path}/runs?"
            + urlencode({"waitForFinish": self.wait_for_finish_seconds})
        )
        run = self._request_json(run_url, body=json.dumps(self.actor_input).encode("utf-8"))
        run_data = run.get("data", {})
        status = run_data.get("status")
        if status != "SUCCEEDED":
            raise RuntimeError(f"Apify Actor {self.actor_id} ended with status {status!r}")
        dataset_id = run_data.get("defaultDatasetId")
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
            yield from items
            offset += len(items)
            if len(items) < page_size:
                break


class JsonlFileAdapter(SourceAdapter):
    """Read JSON Lines produced by a local or external crawler."""

    def __init__(self, *, name: str, path: str, platform: str, brand_query: str | None = None):
        self.name = name
        self.path = Path(path)
        self.platform = platform
        self.brand_query = brand_query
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


def build_adapter(config: Mapping[str, Any], *, apify_token: str | None) -> SourceAdapter:
    """Create an adapter from a source configuration object."""
    adapter_type = str(config.get("type", "")).lower()
    common = {
        "name": str(config["name"]),
        "platform": str(config.get("platform", "unknown")),
        "brand_query": config.get("brand_query"),
    }
    if adapter_type == "apify":
        return ApifyAdapter(
            **common,
            actor_id=str(config["actor_id"]),
            token=apify_token or "",
            actor_input=config.get("actor_input", {}),
            wait_for_finish_seconds=int(config.get("wait_for_finish_seconds", 300)),
            request_timeout_seconds=int(config.get("request_timeout_seconds", 330)),
        )
    if adapter_type == "jsonl":
        return JsonlFileAdapter(**common, path=str(config["path"]))
    raise ValueError(f"Unsupported adapter type {adapter_type!r}; supported: apify, jsonl")
