-- ============================================================================
-- 06_failed_posts.sql
-- Quarantine table for posts that Postgres rejects (FK / type / length errors).
--
-- Fresh databases already get this table from 01_init_schema.sql, and the Spark
-- job applies it automatically on start-up (spark_job.ensure_schema). This file
-- is for manual upgrades:
--
--   docker compose exec -T postgres psql -U postgres -d brand_monitor \
--       < configs/postgres/06_failed_posts.sql
-- ============================================================================

CREATE TABLE IF NOT EXISTS failed_posts (
    failed_id BIGSERIAL PRIMARY KEY,
    post_id TEXT,
    error TEXT NOT NULL,
    payload JSONB NOT NULL,
    failed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    reprocessed BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_failed_posts_failed_at ON failed_posts (failed_at DESC);
