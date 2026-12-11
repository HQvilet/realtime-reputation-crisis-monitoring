-- Entity-link outputs are stored separately from NLP-scored posts.
CREATE TABLE IF NOT EXISTS post_entities (
    post_id VARCHAR(128) NOT NULL REFERENCES raw_posts(post_id) ON DELETE CASCADE,
    brand_id VARCHAR(64) NOT NULL REFERENCES brand_registry(brand_id) ON DELETE CASCADE,
    canonical_name VARCHAR(128) NOT NULL,
    role VARCHAR(32) NOT NULL,
    target_text TEXT NOT NULL,
    link_confidence REAL NOT NULL,
    is_multi_brand BOOLEAN NOT NULL DEFAULT FALSE,
    all_mentioned_brands JSONB NOT NULL DEFAULT '[]'::jsonb,
    entity_details JSONB NOT NULL DEFAULT '[]'::jsonb,
    linked_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (post_id, brand_id)
);

CREATE INDEX IF NOT EXISTS idx_post_entities_brand ON post_entities (brand_id, linked_at DESC);
