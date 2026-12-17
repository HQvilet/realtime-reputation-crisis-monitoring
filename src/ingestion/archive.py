"""Thread-safe daily JSONL archiver for crawled ingestion records."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
VALID_ARCHIVE_MODES = frozenset({"normalized", "raw"})


class JsonlArchiveWriter:
    """Append crawled records to ``<base_dir>/<source>_YYYY-MM-DD.jsonl``."""

    def __init__(self, base_dir: str | Path, *, mode: str = "normalized") -> None:
        normalized_mode = (mode or "normalized").strip().lower()
        if normalized_mode not in VALID_ARCHIVE_MODES:
            raise ValueError(
                f"Unsupported archive mode {mode!r}; expected one of {sorted(VALID_ARCHIVE_MODES)}"
            )
        self.base_dir = Path(base_dir)
        self.mode = normalized_mode
        self._lock = threading.Lock()

    def target_path(self, source_name: str, *, now: Optional[datetime] = None) -> Path:
        ts = now or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)
        safe_source = _SAFE_NAME_RE.sub("_", str(source_name or "source")).strip("_") or "source"
        date_str = ts.strftime("%Y-%m-%d")
        return self.base_dir / f"{safe_source}_{date_str}.jsonl"

    def write(
        self,
        source_name: str,
        *,
        normalized: Mapping[str, Any],
        raw: Mapping[str, Any],
        now: Optional[datetime] = None,
    ) -> Path:
        payload = raw if self.mode == "raw" else normalized
        line = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":"), default=str)
        dest = self.target_path(source_name, now=now)
        with self._lock:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
        return dest
