"""Unit tests for Database Schema, Seed SQL scripts, and Storage Repositories."""

import json
import re
from pathlib import Path
import pytest
from src.storage.db import DatabaseConfig
from src.storage.repositories import (
    BrandRegistryRepository,
    RawPostsRepository,
    PostsScoredRepository,
    EngagementRepository,
    BrandMetricsRepository,
    AlertsRepository,
)


def test_schema_file_definitions():
    schema_path = Path("configs/postgres/01_init_schema.sql")
    assert schema_path.exists(), "01_init_schema.sql must exist"

    sql_content = schema_path.read_text(encoding="utf-8")
    assert len(sql_content) > 1000

    # Verify all 6 core tables are declared
    core_tables = [
        "brand_registry",
        "raw_posts",
        "posts_scored",
        "engagement_snapshots",
        "brand_metrics",
        "alerts",
    ]
    for table in core_tables:
        pattern = rf"CREATE TABLE IF NOT EXISTS {table}\b"
        assert re.search(pattern, sql_content, re.IGNORECASE), f"Missing table definition for {table}"

    # Verify composite primary key on posts_scored
    assert "PRIMARY KEY (post_id, brand_id, created_at)" in sql_content

    # Verify Hypertables and Adaptive TimescaleDB setup
    assert "create_hypertable('posts_scored', 'created_at'" in sql_content
    assert "create_hypertable('engagement_snapshots', 'scraped_at'" in sql_content
    assert "create_hypertable('brand_metrics', 'window_start'" in sql_content

    # Verify high-risk computed column
    assert "is_high_risk BOOLEAN GENERATED ALWAYS AS (crs >= 70.0) STORED" in sql_content


def test_seed_file_integrity():
    seed_path = Path("configs/postgres/02_seed_data.sql")
    assert seed_path.exists(), "02_seed_data.sql must exist"

    seed_content = seed_path.read_text(encoding="utf-8")

    # Verify 14 core brands seeded
    expected_brands = [
        "vinfast", "shopee", "lazada", "grab", "be",
        "vng", "garena", "vtc_game", "mihoyo", "sony_playstation",
        "nintendo", "krafton", "tencent", "nvidia"
    ]
    for brand in expected_brands:
        assert f"'{brand}'" in seed_content, f"Brand {brand} must be present in seed SQL"

    assert "ON CONFLICT (brand_id) DO UPDATE" in seed_content


def test_database_config():
    config = DatabaseConfig(
        host="my-host",
        port=5433,
        dbname="test_db",
        user="test_user",
        password="test_password"
    )
    dsn = config.get_dsn()
    assert "host=my-host" in dsn
    assert "port=5433" in dsn
    assert "dbname=test_db" in dsn
    assert "user=test_user" in dsn


def test_repositories_query_syntax():
    import inspect
    src_raw = inspect.getsource(RawPostsRepository.upsert_post)
    assert "INSERT INTO raw_posts" in src_raw

    src_scored = inspect.getsource(PostsScoredRepository.upsert_batch)
    assert "INSERT INTO posts_scored" in src_scored

    src_metrics = inspect.getsource(BrandMetricsRepository.upsert_metric)
    assert "INSERT INTO brand_metrics" in src_metrics
