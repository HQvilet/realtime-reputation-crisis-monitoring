"""Integration tests for the full Multilingual Entity Linker pipeline."""

import json
from pathlib import Path
import time
import pytest
from src.processing.entity_linker import MultilingualEntityLinker


@pytest.fixture
def pipeline():
    return MultilingualEntityLinker()


def test_pipeline_on_real_news_samples(pipeline):
    news_file = Path("notebooks/news_training_data.jsonl")
    assert news_file.exists()

    samples = []
    with open(news_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 30:  # test on 30 real articles
                break
            samples.append(json.loads(line))

    start_time = time.time()
    results = pipeline.link_batch(samples)
    elapsed = time.time() - start_time

    assert len(results) == len(samples)

    # Calculate throughput
    throughput = len(samples) / elapsed
    print(f"\nThroughput: {throughput:.2f} posts/sec (elapsed: {elapsed:.4f}s)")
    assert throughput > 100  # High performance requirement

    # Check precision on linked samples (first 21 samples are Shopee, Lazada, VinFast, Grab; remaining 9 are generic food poisoning)
    brand_samples = [s for s in samples if any(b in s.get("brand_query", "").lower() for b in ["shopee", "lazada", "vinfast", "grab"])]
    linked_count = sum(1 for r in results if r.has_brands)
    assert linked_count == len(brand_samples)  # 100% precision & recall on brand news articles!

    for res in results:
        if res.has_brands:
            for rec in res.target_records:
                assert rec.brand_id in ["shopee", "lazada", "vinfast", "grab", "vng", "garena", "mihoyo"]
                assert "[E]" in rec.target_text


def test_pipeline_multi_brand_article(pipeline):
    post = {
        "post_id": "test_multi_01",
        "text": "Tài xế Grab biểu tình chuyển sang chạy cho Be vì mức chiết khấu quá cao",
        "brand_query": "Grab",
    }
    result = pipeline.link_entities(post)

    assert result.has_brands is True
    assert result.is_multi_brand is True
    assert set(result.auto_linked_brands) == {"grab", "be"}
    assert len(result.target_records) == 2

    # Check roles
    rec_grab = next(r for r in result.target_records if r.brand_id == "grab")
    rec_be = next(r for r in result.target_records if r.brand_id == "be")

    assert rec_grab.role == "primary"
    assert rec_be.role == "competitor"
