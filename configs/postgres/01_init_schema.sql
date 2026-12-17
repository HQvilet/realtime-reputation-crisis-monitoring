-- ============================================================================
-- 01_init_schema.sql
-- Realtime Reputation & Crisis Monitoring - Database Schema
-- Compatible with: TimescaleDB, Neon Serverless Postgres, Vanilla PostgreSQL 15+
-- ============================================================================

-- 0. Extensions (Try TimescaleDB, UUID-OSSP)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
DO $$
BEGIN
    BEGIN
        CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;
        RAISE NOTICE 'TimescaleDB extension successfully enabled.';
    EXCEPTION WHEN OTHERS THEN
        RAISE NOTICE 'TimescaleDB extension not available or skipped (running in standard Postgres mode).';
    END;
END $$;

-- ============================================================================
-- 1. BRAND REGISTRY (Catalog of monitored brands)
-- ============================================================================
CREATE TABLE IF NOT EXISTS brand_registry (
    brand_id VARCHAR(64) PRIMARY KEY,
    canonical_name VARCHAR(128) NOT NULL,
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    products JSONB NOT NULL DEFAULT '[]'::jsonb,
    domains JSONB NOT NULL DEFAULT '[]'::jsonb,
    ambiguous_aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    target_languages JSONB NOT NULL DEFAULT '["vi", "en"]'::jsonb,
    description TEXT,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_brand_registry_active ON brand_registry (is_active);

-- ============================================================================
-- 2. RAW POSTS (Single storage of raw crawled articles / posts)
-- ============================================================================
CREATE TABLE IF NOT EXISTS raw_posts (
    post_id VARCHAR(128) PRIMARY KEY,
    platform VARCHAR(32) NOT NULL,
    url TEXT NOT NULL,
    text TEXT NOT NULL,
    clean_text TEXT,
    author_id VARCHAR(128),
    author_name VARCHAR(256),
    lang VARCHAR(10) DEFAULT 'vi',
    brand_query TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    scraped_at TIMESTAMPTZ NOT NULL,
    is_truncated BOOLEAN DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_raw_posts_created_at ON raw_posts (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_raw_posts_platform ON raw_posts (platform, created_at DESC);

-- ============================================================================
-- 3. POSTS SCORED (Target-dependent Sentiment, Crisis Scoring & NLP results)
-- Partitioned by created_at. Multiple records per post if multiple brands are linked.
-- ============================================================================
CREATE TABLE IF NOT EXISTS posts_scored (
    post_id VARCHAR(128) NOT NULL,
    brand_id VARCHAR(64) NOT NULL REFERENCES brand_registry(brand_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL,
    scored_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    lang VARCHAR(10) NOT NULL DEFAULT 'vi',
    platform VARCHAR(32) NOT NULL,
    url TEXT NOT NULL,
    role VARCHAR(32) NOT NULL DEFAULT 'primary', -- 'primary' | 'competitor' | 'secondary'
    link_confidence REAL NOT NULL DEFAULT 1.0,
    neg_prob REAL NOT NULL DEFAULT 0.0,
    anger_prob REAL DEFAULT 0.0,
    disgust_prob REAL DEFAULT 0.0,
    sentiment_label VARCHAR(32) DEFAULT 'neutral', -- 'negative' | 'neutral' | 'positive'
    topics JSONB DEFAULT '[]'::jsonb,
    aspects JSONB NOT NULL DEFAULT '[]'::jsonb,
    crisis_type JSONB DEFAULT '[]'::jsonb,
    severity_topic REAL NOT NULL DEFAULT 0.0,
    spam_prob REAL DEFAULT 0.0,
    is_duplicate BOOLEAN DEFAULT FALSE,
    cluster_id VARCHAR(64),
    crs REAL NOT NULL DEFAULT 0.0,
    sentiment_probs JSONB NOT NULL DEFAULT '{}'::jsonb,
    emotion_probs JSONB NOT NULL DEFAULT '{}'::jsonb,
    crisis_probs JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_version VARCHAR(64),
    is_high_risk BOOLEAN GENERATED ALWAYS AS (crs >= 70.0) STORED,
    PRIMARY KEY (post_id, brand_id, created_at)
);

-- Indexes optimized for Grafana dashboards & real-time streaming queries
CREATE INDEX IF NOT EXISTS idx_posts_scored_brand_crs ON posts_scored (brand_id, crs DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_posts_scored_brand_time ON posts_scored (brand_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_posts_scored_high_risk ON posts_scored (brand_id, created_at DESC) WHERE crs >= 70.0;
CREATE INDEX IF NOT EXISTS idx_posts_scored_lang_platform ON posts_scored (created_at DESC, lang, platform);

-- ============================================================================
-- 4. ENGAGEMENT SNAPSHOTS (Time-series interaction metrics for velocity / acceleration)
-- ============================================================================
CREATE TABLE IF NOT EXISTS engagement_snapshots (
    post_id VARCHAR(128) NOT NULL,
    scraped_at TIMESTAMPTZ NOT NULL,
    likes INT NOT NULL DEFAULT 0,
    comments INT NOT NULL DEFAULT 0,
    shares INT NOT NULL DEFAULT 0,
    followers INT,
    verified BOOLEAN,
    velocity REAL DEFAULT 0.0,
    acceleration REAL DEFAULT 0.0,
    PRIMARY KEY (post_id, scraped_at)
);

CREATE INDEX IF NOT EXISTS idx_engagement_post_time ON engagement_snapshots (post_id, scraped_at DESC);

-- ============================================================================
-- 5. BRAND METRICS (Sliding-window aggregated BCI & burst detection)
-- ============================================================================
CREATE TABLE IF NOT EXISTS brand_metrics (
    brand_id VARCHAR(64) NOT NULL REFERENCES brand_registry(brand_id) ON DELETE CASCADE,
    window_start TIMESTAMPTZ NOT NULL,
    window_size VARCHAR(16) NOT NULL, -- '5m', '15m', '60m', '24h'
    window_end TIMESTAMPTZ NOT NULL,
    volume INT NOT NULL DEFAULT 0,
    neg_share REAL NOT NULL DEFAULT 0.0,
    n_high INT NOT NULL DEFAULT 0,
    max_crs REAL NOT NULL DEFAULT 0.0,
    p90_crs REAL NOT NULL DEFAULT 0.0,
    unique_authors INT NOT NULL DEFAULT 0,
    platform_count INT NOT NULL DEFAULT 0,
    bci REAL NOT NULL DEFAULT 0.0,
    level INT NOT NULL DEFAULT 0, -- 0..4 (0=Normal, 1=Watch, 2=Notice, 3=Critical, 4=Emergency)
    anomaly_score REAL DEFAULT 0.0,
    is_anomaly BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (brand_id, window_start, window_size)
);

CREATE INDEX IF NOT EXISTS idx_brand_metrics_brand_window ON brand_metrics (brand_id, window_size, window_start DESC);
CREATE INDEX IF NOT EXISTS idx_brand_metrics_bci_level ON brand_metrics (brand_id, level DESC, window_start DESC);

-- ============================================================================
-- 6. ALERTS (Crisis alert events & human feedback logs)
-- ============================================================================
CREATE TABLE IF NOT EXISTS alerts (
    alert_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    brand_id VARCHAR(64) NOT NULL REFERENCES brand_registry(brand_id) ON DELETE CASCADE,
    level INT NOT NULL, -- 1..4
    bci REAL NOT NULL,
    top_crisis_type VARCHAR(64) NOT NULL,
    top_post_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    summary TEXT,
    status VARCHAR(32) NOT NULL DEFAULT 'open', -- 'open', 'acknowledged', 'investigating', 'resolved', 'false_alarm'
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    acknowledged_at TIMESTAMPTZ,
    acknowledged_by VARCHAR(128),
    feedback_correct BOOLEAN,
    feedback_notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_brand_status ON alerts (brand_id, status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_open ON alerts (status, created_at DESC) WHERE status = 'open';

-- ============================================================================
-- 6b. FAILED POSTS (quarantine for rows Postgres rejects, e.g. FK/type errors)
-- Keeps one unwritable post from blocking the whole streaming micro-batch.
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

-- ============================================================================
-- 7. ADAPTIVE TIMESCALEDB SETUP (Hypertables, Compression & Retention)
-- Automatically activates if TimescaleDB extension is available; skips gracefully if not.
-- ============================================================================
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
        -- Create Hypertables
        PERFORM create_hypertable('posts_scored', 'created_at', if_not_exists => TRUE, chunk_time_interval => INTERVAL '1 day');
        PERFORM create_hypertable('engagement_snapshots', 'scraped_at', if_not_exists => TRUE, chunk_time_interval => INTERVAL '1 day');
        PERFORM create_hypertable('brand_metrics', 'window_start', if_not_exists => TRUE, chunk_time_interval => INTERVAL '7 days');
        RAISE NOTICE 'Hypertables successfully initialized for posts_scored, engagement_snapshots, and brand_metrics.';

        -- Try enabling Compression (available in Timescale Community, not in Apache-only/Neon)
        BEGIN
            ALTER TABLE posts_scored SET (timescaledb.compress, timescaledb.compress_segmentby = 'brand_id');
            PERFORM add_compression_policy('posts_scored', INTERVAL '7 days', if_not_exists => TRUE);
            RAISE NOTICE 'TimescaleDB compression policy applied to posts_scored.';
        EXCEPTION WHEN OTHERS THEN
            RAISE NOTICE 'TimescaleDB compression not supported on this host (e.g. Neon Apache-2.0 edition). Skipped.';
        END;

        -- Try enabling Retention Policies (drop old raw snapshots to prevent disk exhaustion)
        BEGIN
            PERFORM add_retention_policy('engagement_snapshots', INTERVAL '30 days', if_not_exists => TRUE);
            PERFORM add_retention_policy('posts_scored', INTERVAL '90 days', if_not_exists => TRUE);
            RAISE NOTICE 'TimescaleDB retention policies applied.';
        EXCEPTION WHEN OTHERS THEN
            RAISE NOTICE 'TimescaleDB retention policy skipped.';
        END;
    ELSE
        RAISE NOTICE 'Running without TimescaleDB extension. Using standard PostgreSQL tables.';
    END IF;
END $$;
