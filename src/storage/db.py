"""Database connection pooling and query execution utilities for PostgreSQL & TimescaleDB."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

import psycopg2
from psycopg2 import pool
from psycopg2.extras import DictCursor, execute_batch, execute_values
from src.config import settings


@dataclass
class DatabaseConfig:
    """PostgreSQL / TimescaleDB connection configuration."""

    host: str = field(default_factory=lambda: settings.postgres_host)
    port: int = field(default_factory=lambda: settings.postgres_port)
    dbname: str = field(default_factory=lambda: settings.postgres_db)
    user: str = field(default_factory=lambda: settings.postgres_user)
    password: str = field(default_factory=lambda: settings.postgres_password)
    database_url: Optional[str] = field(default_factory=lambda: settings.database_url)
    min_conn: int = 1
    max_conn: int = 20

    def get_dsn(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"host={self.host} port={self.port} dbname={self.dbname} "
            f"user={self.user} password={self.password}"
        )


class DatabasePool:
    """Singleton connection pool manager."""

    _instance: Optional[DatabasePool] = None
    _pool: Optional[pool.ThreadedConnectionPool] = None

    def __init__(self, config: Optional[DatabaseConfig] = None):
        self.config = config or DatabaseConfig()

    @classmethod
    def get_instance(cls, config: Optional[DatabaseConfig] = None) -> DatabasePool:
        if cls._instance is None:
            cls._instance = cls(config)
        return cls._instance

    def init_pool(self):
        if self._pool is None or self._pool.closed:
            self._pool = pool.ThreadedConnectionPool(
                minconn=self.config.min_conn,
                maxconn=self.config.max_conn,
                dsn=self.config.get_dsn(),
            )

    def close_all(self):
        if self._pool is not None and not self._pool.closed:
            self._pool.closeall()
            self._pool = None

    @contextmanager
    def get_connection(self) -> Generator[psycopg2.extensions.connection, None, None]:
        self.init_pool()
        assert self._pool is not None
        conn = self._pool.getconn()
        try:
            yield conn
        finally:
            self._pool.putconn(conn)

    @contextmanager
    def get_cursor(
        self, commit: bool = False
    ) -> Generator[DictCursor, None, None]:
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=DictCursor) as cur:
                try:
                    yield cur
                    if commit:
                        conn.commit()
                except Exception:
                    conn.rollback()
                    raise


# Convenience module-level functions
def get_db_cursor(commit: bool = False):
    return DatabasePool.get_instance().get_cursor(commit=commit)


def execute_query(query: str, params: Optional[Tuple | Dict] = None, commit: bool = False) -> List[Dict[str, Any]]:
    """Execute a read/write query and return list of dicts if returning rows."""
    with get_db_cursor(commit=commit) as cur:
        cur.execute(query, params or ())
        if cur.description:
            return [dict(row) for row in cur.fetchall()]
        return []


def batch_insert(query: str, param_list: List[Tuple | Dict], commit: bool = True):
    """Execute batch insert using execute_batch."""
    if not param_list:
        return
    with get_db_cursor(commit=commit) as cur:
        execute_batch(cur, query, param_list)


def fast_execute_values(query: str, values: List[Tuple], template: Optional[str] = None, commit: bool = True):
    """Fast bulk insert using psycopg2 execute_values."""
    if not values:
        return
    with get_db_cursor(commit=commit) as cur:
        execute_values(cur, query, values, template=template)
