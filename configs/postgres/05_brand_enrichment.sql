-- ============================================================================
-- 05_brand_enrichment.sql
-- Staging & audit table for automatic brand discovery (Tier-4 NER + LLM).
-- ============================================================================

CREATE TABLE IF NOT EXISTS brand_candidates (
    normalized_name VARCHAR(128) PRIMARY KEY,
    display_name VARCHAR(128) NOT NULL,
    mention_count INT NOT NULL DEFAULT 1,
    distinct_posts INT NOT NULL DEFAULT 1,
    sample_post_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    sample_contexts JSONB NOT NULL DEFAULT '[]'::jsonb,
    status VARCHAR(32) NOT NULL DEFAULT 'discovered', -- discovered | enriched | auto_registered | approved | rejected
    llm_model VARCHAR(128),
    enrichment_confidence REAL DEFAULT 0.0,
    enriched_payload JSONB,
    registered_brand_id VARCHAR(64) REFERENCES brand_registry(brand_id) ON DELETE SET NULL,
    rejection_reason TEXT,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    enriched_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_brand_candidates_status
    ON brand_candidates (status, mention_count DESC, last_seen_at DESC);
