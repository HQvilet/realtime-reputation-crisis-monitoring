-- ============================================================================
-- 05_aspects.sql
-- Adds the structured aspect + opinion span column to posts_scored.
--
-- Fresh databases already get this column from 01_init_schema.sql. This file
-- allows upgrading existing Docker volumes in place:
--
--   docker compose exec -T postgres psql -U postgres -d brand_monitor \
--       < configs/postgres/05_aspects.sql
-- ============================================================================

ALTER TABLE posts_scored
    ADD COLUMN IF NOT EXISTS aspects JSONB NOT NULL DEFAULT '[]'::jsonb;

COMMENT ON COLUMN posts_scored.aspects IS
    'Entity-aware aspect mentions with term, span, opinion_span, sentiment and confidence.';
