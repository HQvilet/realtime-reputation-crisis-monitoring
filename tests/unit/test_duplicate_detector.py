"""Unit tests for MinHash / LSH near-duplicate detection and clustering."""

from __future__ import annotations

from src.processing.duplicate_detector import (
    MinHashDuplicateDetector,
    build_shingles,
    jaccard_similarity,
)


def test_detect_batch_clusters_near_duplicate_campaign_posts():
    detector = MinHashDuplicateDetector(threshold=0.70)
    posts = [
        {
            "post_id": "p1",
            "created_at": "2026-12-01T00:00:00Z",
            "text": "Xe điện VinFast VF8 bị lỗi pin nghiêm trọng khiến nhiều khách hàng bức xúc tại Hà Nội https://t.co/abc",
        },
        {
            "post_id": "p2",
            "created_at": "2026-12-01T00:01:00Z",
            "text": "Xe điện VinFast VF8 bị lỗi pin nghiêm trọng khiến nhiều khách hàng bức xúc tại Hà Nội!!! https://t.co/xyz",
        },
        {
            "post_id": "p3",
            "created_at": "2026-12-01T00:02:00Z",
            "text": "Grab tung chương trình ưu đãi giao đồ ăn GrabFood miễn phí vận chuyển cuối tuần",
        },
    ]

    matches = detector.detect_batch(posts)

    assert matches["p1"].is_duplicate is False
    assert matches["p2"].is_duplicate is True
    assert matches["p1"].cluster_id is not None
    assert matches["p2"].cluster_id == matches["p1"].cluster_id
    assert matches["p2"].canonical_post_id == "p1"
    assert matches["p2"].similarity >= 0.70

    assert matches["p3"].is_duplicate is False
    assert matches["p3"].cluster_id is None


def test_seed_reference_posts_catches_cross_batch_duplicates():
    detector = MinHashDuplicateDetector(threshold=0.70)
    detector.seed_reference_posts(
        [
            (
                "hist-1",
                "Khách hàng phản ánh dịch vụ giao hàng Shopee Express chậm trễ kéo dài nhiều ngày liên tiếp",
            )
        ]
    )

    matches = detector.detect_batch(
        [
            {
                "post_id": "new-1",
                "created_at": "2026-12-02T01:00:00Z",
                "text": "Khách hàng phản ánh dịch vụ giao hàng Shopee Express chậm trễ kéo dài nhiều ngày liên tiếp!",
            }
        ]
    )

    assert matches["new-1"].is_duplicate is True
    assert matches["new-1"].canonical_post_id == "hist-1"
    assert matches["new-1"].cluster_id is not None


def test_distinct_posts_below_threshold_are_not_marked_duplicate():
    a = build_shingles("Shopee giảm giá lớn mùa hè cho đơn hàng thời trang")
    b = build_shingles("VinFast khai trương trạm sạc mới tại Đà Nẵng")
    assert jaccard_similarity(a, b) < 0.70

    detector = MinHashDuplicateDetector(threshold=0.70)
    matches = detector.detect_batch(
        [
            {"post_id": "a", "text": "Shopee giảm giá lớn mùa hè cho đơn hàng thời trang"},
            {"post_id": "b", "text": "VinFast khai trương trạm sạc mới tại Đà Nẵng"},
        ]
    )
    assert matches["a"].is_duplicate is False
    assert matches["b"].is_duplicate is False


def test_detect_batch_orders_mixed_timezones_chronologically():
    detector = MinHashDuplicateDetector(threshold=0.70)
    clone_text = "Xe điện VinFast VF8 bị lỗi pin nghiêm trọng tại Hà Nội cần kiểm tra gấp"
    # 06:30+07:00 == 23:30Z previous day (strictly earlier than 00:05Z),
    # even though string comparison would wrongly sort "2026-12-01T00:05:00Z" first.
    matches = detector.detect_batch(
        [
            {"post_id": "later_utc", "created_at": "2026-12-01T00:05:00Z", "text": clone_text},
            {"post_id": "earlier_ict", "created_at": "2026-12-01T06:30:00+07:00", "text": clone_text + "!"},
        ]
    )
    assert matches["earlier_ict"].is_duplicate is False
    assert matches["later_utc"].is_duplicate is True
    assert matches["later_utc"].canonical_post_id == "earlier_ict"
