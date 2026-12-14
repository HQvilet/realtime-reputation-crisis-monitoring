"""Kafka publishing with a durable SQLite outbox for broker outages."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

from src.ingestion.contracts import encode_json

logger = logging.getLogger(__name__)


class SQLiteSpool:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS pending_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                message_key BLOB NOT NULL,
                payload BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
            )"""
        )
        self.connection.commit()

    def enqueue(self, topic: str, key: bytes, payload: bytes) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO pending_messages(topic, message_key, payload) VALUES (?, ?, ?)",
                (topic, key, payload),
            )

    def pending(self, limit: int = 100) -> list[Tuple[int, str, bytes, bytes]]:
        rows = self.connection.execute(
            "SELECT id, topic, message_key, payload FROM pending_messages ORDER BY id LIMIT ?",
            (limit,),
        ).fetchall()
        return [(int(row[0]), str(row[1]), bytes(row[2]), bytes(row[3])) for row in rows]

    def remove(self, message_id: int) -> None:
        with self.connection:
            self.connection.execute("DELETE FROM pending_messages WHERE id = ?", (message_id,))

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM pending_messages").fetchone()[0])

    def close(self) -> None:
        self.connection.close()


class KafkaPublisher:
    def __init__(
        self, *, bootstrap_servers: str, spool_path: str,
        retries: int = 3, retry_backoff_seconds: float = 1.0,
        request_timeout_ms: int = 10000,
    ):
        try:
            from kafka import KafkaProducer
        except ImportError as exc:
            raise RuntimeError("Install kafka-python to publish ingestion messages") from exc
        servers = [server.strip() for server in bootstrap_servers.split(",") if server.strip()]
        if not servers:
            raise ValueError("KAFKA_BOOTSTRAP_SERVERS must contain at least one broker")
        self.retries = max(1, retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._lock = threading.Lock()
        self.spool = SQLiteSpool(spool_path)
        self.producer = KafkaProducer(
            bootstrap_servers=servers,
            key_serializer=None,
            value_serializer=None,
            acks="all",
            retries=self.retries,
            max_in_flight_requests_per_connection=1,
            request_timeout_ms=request_timeout_ms,
        )

    def _send(self, topic: str, key: bytes, payload: bytes) -> None:
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                self.producer.send(topic, key=key, value=payload).get(timeout=30)
                return
            except Exception as exc:  # Kafka client can raise several transport exceptions
                last_error = exc
                if attempt + 1 < self.retries:
                    time.sleep(self.retry_backoff_seconds * (2 ** attempt))
        assert last_error is not None
        raise last_error

    def flush_spool(self, batch_size: int = 100) -> int:
        with self._lock:
            return self._flush_spool_locked(batch_size)

    def _flush_spool_locked(self, batch_size: int = 100) -> int:
        delivered = 0
        while True:
            batch = self.spool.pending(batch_size)
            if not batch:
                return delivered
            for message_id, topic, key, payload in batch:
                try:
                    self._send(topic, key, payload)
                except Exception:
                    logger.warning("Kafka unavailable; %d messages remain in SQLite spool", self.spool.count())
                    return delivered
                self.spool.remove(message_id)
                delivered += 1

    def publish(self, topic: str, key: str, message: Dict[str, Any]) -> bool:
        key_bytes = key.encode("utf-8")
        payload = encode_json(message)
        with self._lock:
            if self.spool.count():
                self._flush_spool_locked()
            if self.spool.count():
                self.spool.enqueue(topic, key_bytes, payload)
                return False
            try:
                self._send(topic, key_bytes, payload)
                return True
            except Exception as exc:
                self.spool.enqueue(topic, key_bytes, payload)
                logger.warning("Queued message for topic %s in SQLite spool: %s", topic, exc)
                return False

    def close(self) -> None:
        with self._lock:
            try:
                self._flush_spool_locked()
                self.producer.flush(timeout=10)
            finally:
                self.producer.close(timeout=10)
                self.spool.close()
