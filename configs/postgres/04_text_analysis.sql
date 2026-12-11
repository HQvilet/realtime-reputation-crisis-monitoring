-- ============================================================================
-- 04_text_analysis.sql
-- Adds the Phase-B classifier outputs to posts_scored.
--
-- Fresh databases already get these columns from 01_init_schema.sql. This file
-- exists so existing Docker volumes (created before the text-analysis pipeline)
-- can be upgraded in place:
--
--   docker compose exec -T postgres psql -U postgres -d brand_monitor \
--       < configs/postgres/04_text_analysis.sql
-- ============================================================================

ALTER TABLE posts_scored
    ADD COLUMN IF NOT EXISTS sentiment_probs JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS emotion_probs JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS crisis_probs JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS model_version VARCHAR(64);

COMMENT ON COLUMN posts_scored.sentiment_probs IS
    'Calibrated 3-class sentiment probabilities (negative/neutral/positive).';
COMMENT ON COLUMN posts_scored.emotion_probs IS
    'Sigmoid probabilities for the 7 emotion labels.';
COMMENT ON COLUMN posts_scored.crisis_probs IS
    'Raw sigmoid probabilities for all 12 crisis taxonomy labels.';
COMMENT ON COLUMN posts_scored.model_version IS
    'Phase-B artifact identifier (base checkpoint + validation F1).';
