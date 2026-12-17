"""Inspect live PostgreSQL pipeline counts and top scored posts after running ingestion.

Example:
    python scripts/check_pipeline_status.py
    python scripts/check_pipeline_status.py --limit 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dashboard.queries import fetch_brand_crs_summary, fetch_scored_posts_with_entities, open_connection


def main() -> int:
    parser = argparse.ArgumentParser(description="Check PostgreSQL pipeline status & recent scored posts.")
    parser.add_argument("--limit", type=int, default=5, help="Number of recent scored posts to display.")
    args = parser.parse_args()

    conn = open_connection()
    try:
        tables = [
            "brand_registry",
            "raw_posts",
            "post_entities",
            "posts_scored",
            "engagement_snapshots",
            "brand_metrics",
            "alerts",
        ]
        print("=== PostgreSQL Table Counts ===")
        with conn.cursor() as cur:
            for tbl in tables:
                cur.execute(f"SELECT COUNT(*) FROM {tbl};")
                cnt = cur.fetchone()[0]
                print(f"  {tbl:<22s}: {cnt:,}")

        summary = fetch_brand_crs_summary(conn)
        if summary:
            print("\n=== Brand CRS Summary ===")
            for row in summary:
                print(
                    f"  {row['brand_id']:<18s} | posts={row['posts']:<4d} "
                    f"| avg_crs={row['avg_crs']:<5.1f} | max_crs={row['max_crs']:<5.1f} "
                    f"| high_risk={row['high_risk']}"
                )

        recent = fetch_scored_posts_with_entities(conn, sort_by="created_at", limit=args.limit)
        if recent:
            print(f"\n=== Latest {len(recent)} Scored Posts ===")
            for r in recent:
                print(
                    f"  [{r['platform']}] {r['post_id']} | {r['canonical_name']} "
                    f"(conf={r['link_confidence']:.2f}) | CRS={r['crs']:.1f} ({r['sentiment']}) "
                    f"| {r['text_preview'][:80]}"
                )
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
