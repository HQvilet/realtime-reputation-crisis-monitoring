"""Script demo chạy thử module Nhận diện & Liên kết thương hiệu trên news_training_data.jsonl"""

import json
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.processing.entity_linker import MultilingualEntityLinker

def main():
    data_path = Path("notebooks/news_training_data.jsonl")
    if not data_path.exists():
        print(f"Error: File không tồn tại: {data_path}")
        return

    # Khởi tạo pipeline
    print("-> Đang khởi tạo MultilingualEntityLinker...")
    linker = MultilingualEntityLinker()

    # Đọc mẫu bài viết
    samples = []
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 10:  # Chạy thử 10 bài đầu tiên
                break
            samples.append(json.loads(line))

    print(f"-> Đang chạy thử trên {len(samples)} bài viết đầu tiên...\n")

    t0 = time.time()
    results = linker.link_batch(samples)
    elapsed = time.time() - t0

    for idx, (post, res) in enumerate(zip(samples, results), 1):
        print(f"==================== BÀI VIẾT #{idx} ====================")
        print(f"Tiêu đề / Text: {post.get('text')}")
        print(f"Brand Query   : {post.get('brand_query')}")
        print(f"URL           : {post.get('url')[:60]}...")
        print(f"Có thương hiệu: {res.has_brands} | Đa thương hiệu: {res.is_multi_brand}")
        
        if res.has_brands:
            print("\n[Thực thể nhận diện được]:")
            for ent in res.entities:
                print(f"  * Brand: {ent.canonical_name:<12} (ID: {ent.brand_id}) | "
                      f"Mention: '{ent.matched_mention}' | "
                      f"Tier: {ent.match_tier:<8} | "
                      f"Confidence: {ent.link_confidence:.2f} | "
                      f"Status: {ent.status.value}")

            print("\n[Bản ghi Target-dependent cho mô hình Sentiment & posts_scored]:")
            for rec in res.target_records:
                print(f"  -> [{rec.brand_id.upper()} | Vai trò: {rec.role}]")
                print(f"     Nội dung gắn thẻ: \"{rec.target_text}\"")
        else:
            print("  (Không có thương hiệu trong danh mục theo dõi - bài viết generic)")
        print()

    print("=" * 60)
    print(f"Đã xử lý {len(samples)} bài trong {elapsed:.4f}s ({len(samples)/elapsed:.1f} bài/giây).")

if __name__ == "__main__":
    main()
