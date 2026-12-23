"""Collect and replay real historical brand crisis incidents to validate CRS & BCI (Priority 5 / Reviewer 3.4).

Workflow:
  1. Collect real historical articles from Google News RSS (free, supports exact
     ``after:`` / ``before:`` date ranges) for documented brand incidents,
     splitting each timeline into:
       - Baseline period (7-14 days before t0): establishes empirical 14-day
         mean/std volume & negative share and measures False Positives (FP).
       - Incident period (t0 .. t0 + several days): measures Recall (whether
         the system alerts), Detection Delay (early/late vs t0), and Peak BCI.
  2. Save collected raw_mentions JSONL files to ``data/evaluation/incidents/``.
  3. Export a combined chronological replay JSONL file (``--export``) for
     replaying through Kafka/Spark (``scripts/run_ingestion_jsonl.py``).
  4. Replay each incident through MultilingualEntityLinker -> Classifier ->
     CRS -> BCI (24h & 60m windows) and output a validation table.

Usage:
  python scripts/collect_and_validate_incidents.py --collect
  python scripts/collect_and_validate_incidents.py --export
  python scripts/collect_and_validate_incidents.py --validate --backend ensemble
  python scripts/collect_and_validate_incidents.py --collect --export --validate --backend tfidf_lr
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.processing.brand_registry import BrandRegistry
from src.processing.crisis_classifier import get_classifier
from src.processing.entity_linker import MultilingualEntityLinker
from src.scoring.bci import (
    BaselineStats,
    HIGH_RISK_CRS_THRESHOLD,
    NEGATIVE_PROB_THRESHOLD,
    align_window_start,
    compute_bci,
)
from src.scoring.crs import (
    activate_crisis_types,
    author_reach,
    compute_crs,
    engagement_norm_proxy,
    raw_engagement,
    resolve_thresholds,
    severity_topic,
)

REGISTRY_PATH = REPO_ROOT / "notebooks" / "brand_registry.jsonl"
INCIDENTS_DIR = REPO_ROOT / "data" / "evaluation" / "incidents"
DEFAULT_EXPORT_PATH = REPO_ROOT / "data" / "samples" / "test1.jsonl"


@dataclass(frozen=True)
class IncidentSpec:
    incident_id: str
    title: str
    brand_id: str
    query: str
    baseline_start: str   # YYYY-MM-DD
    incident_start: str   # YYYY-MM-DDTHH:MM:SSZ (t0)
    incident_end: str     # YYYY-MM-DD
    hl: str = "vi"
    gl: str = "VN"
    ceid: str = "VN:vi"


DEFAULT_INCIDENTS: Tuple[IncidentSpec, ...] = (
    IncidentSpec(
        incident_id="vng_leadership_check_2024_09",
        title="VNG bị kiểm tra trụ sở & biến động lãnh đạo (09/2024)",
        brand_id="vng",
        query="VNG",
        baseline_start="2024-08-22",
        incident_start="2024-09-06T00:00:00Z",
        incident_end="2024-09-14",
    ),
    IncidentSpec(
        incident_id="nvidia_deepseek_crash_2025_01",
        title="NVIDIA bốc hơi gần 600 tỷ USD vì DeepSeek (01/2025)",
        brand_id="nvidia",
        query="Nvidia",
        baseline_start="2025-01-12",
        incident_start="2025-01-27T00:00:00Z",
        incident_end="2025-02-03",
    ),
    IncidentSpec(
        incident_id="nvidia_ceo_scandal_2026_11",
        title="NVIDIA bê bối CEO Jensen Huang & điều tra SEC (11/2026)",
        brand_id="nvidia",
        query="Nvidia",
        baseline_start="2026-10-28",
        incident_start="2026-11-12T00:00:00Z",
        incident_end="2026-11-28",
    ),
)


def fetch_google_news_rss(
    query: str,
    after_date: str,
    before_date: str,
    *,
    hl: str = "vi",
    gl: str = "VN",
    ceid: str = "VN:vi",
) -> List[Dict[str, object]]:
    """Fetch articles from Google News RSS within [after_date, before_date]."""
    full_q = f"{query} after:{after_date} before:{before_date}"
    url = (
        "https://news.google.com/rss/search?"
        + urllib.parse.urlencode({"q": full_q, "hl": hl, "gl": gl, "ceid": ceid})
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; SE363-CrisisValidator/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    items: List[Dict[str, object]] = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source_name = (source_el.text or "GoogleNews").strip() if source_el is not None else "GoogleNews"
        if not title or not pub_raw:
            continue
        try:
            dt = email.utils.parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
        except Exception:
            continue
        pid = "gnews_" + hashlib.sha1(f"{title}|{dt.isoformat()}".encode("utf-8")).hexdigest()[:16]
        items.append({
            "post_id": pid,
            "platform": "news",
            "url": link,
            "text": title,
            "author_id": source_name.lower().replace(" ", "_"),
            "author_name": source_name,
            "followers": 250000,   # báo chí chính thống
            "verified": True,
            "likes": 0,
            "comments": 0,
            "shares": 0,
            "lang": hl,
            "created_at": dt.isoformat(),
            "scraped_at": dt.isoformat(),
            "source": "google_news_rss",
        })
    return items


def collect_incident(spec: IncidentSpec, *, force: bool = False) -> Path:
    """Collect baseline + incident period articles in 3-day chunks to avoid RSS 100-item cap."""
    out_path = INCIDENTS_DIR / f"{spec.incident_id}.jsonl"
    if out_path.is_file() and not force:
        existing = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
        if existing:
            print(f"Reuse cached {spec.incident_id}: total={len(existing)} -> {out_path.name}")
            return out_path
    start_dt = datetime.strptime(spec.baseline_start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(spec.incident_end, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    seen_ids = set()
    all_posts: List[Dict[str, object]] = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(cur + timedelta(days=3), end_dt)
        a_str = cur.strftime("%Y-%m-%d")
        b_str = nxt.strftime("%Y-%m-%d")
        try:
            chunk = fetch_google_news_rss(
                spec.query, a_str, b_str, hl=spec.hl, gl=spec.gl, ceid=spec.ceid
            )
            for p in chunk:
                if p["post_id"] not in seen_ids:
                    seen_ids.add(p["post_id"])
                    all_posts.append(p)
        except Exception as exc:
            print(f"  [WARN] {spec.incident_id} {a_str}..{b_str}: {exc}")
        cur = nxt
        time.sleep(0.4)

    all_posts.sort(key=lambda x: str(x["created_at"]))
    INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = INCIDENTS_DIR / f"{spec.incident_id}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for p in all_posts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    t0 = datetime.fromisoformat(spec.incident_start.replace("Z", "+00:00"))
    n_base = sum(1 for p in all_posts if datetime.fromisoformat(str(p["created_at"])) < t0)
    n_inc = len(all_posts) - n_base
    print(f"Collected {spec.incident_id}: total={len(all_posts)} (baseline={n_base}, incident={n_inc}) -> {out_path.name}")
    return out_path


def validate_incident(
    spec: IncidentSpec,
    linker: MultilingualEntityLinker,
    classifier,
    *,
    window_size: str = "24h",
    alert_level_threshold: int = 2,
    news_reweight: bool = False,
) -> Dict[str, object]:
    path = INCIDENTS_DIR / f"{spec.incident_id}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing collected file: {path}. Run with --collect first.")

    posts = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    t0 = datetime.fromisoformat(spec.incident_start.replace("Z", "+00:00"))
    thresholds = resolve_thresholds()

    # 1. Link & filter posts mentioning the target brand
    brand_posts = []
    for p in posts:
        link_res = linker.link_entities(p)
        if spec.brand_id in link_res.auto_linked_brands:
            brand_posts.append(p)

    if not brand_posts:
        return {"incident_id": spec.incident_id, "title": spec.title, "linked_posts": 0, "detected": False}

    # 2. Classify in one batch
    texts = [str(p["text"]) for p in brand_posts]
    preds = classifier.classify(texts, batch_size=16)

    # 3. Compute per-post CRS & bucket into tumbling windows
    buckets: Dict[datetime, List[Tuple[Dict, float, float]]] = defaultdict(list)
    for p, pred in zip(brand_posts, preds):
        activated = activate_crisis_types(pred.crisis_probs, thresholds=thresholds)
        sev = severity_topic(activated)
        eng = raw_engagement(p.get("likes"), p.get("comments"), p.get("shares"))
        eng_norm = engagement_norm_proxy(eng)
        is_news_no_eng = p.get("platform") == "news" and eng == 0.0
        crs_res = compute_crs(
            neg_prob=pred.neg_prob,
            anger_prob=pred.emotion_probs.get("anger", 0.0),
            disgust_prob=pred.emotion_probs.get("disgust", 0.0),
            severity=sev,
            source_reach=author_reach(p.get("followers")),
            verified=bool(p.get("verified")),
            engagement_norm=eng_norm,
            has_engagement=not (is_news_no_eng and (news_reweight or True)),
        )
        effective_crs = crs_res.crs
        ts = datetime.fromisoformat(str(p["created_at"]))
        w_start = align_window_start(ts, window_size)
        buckets[w_start].append((p, effective_crs, pred.neg_prob))

    # 4. Build empirical baseline from pre-incident windows (t < t0)
    sorted_windows = sorted(buckets.keys())
    base_vols = []
    base_negs = []
    for w in sorted_windows:
        if w < align_window_start(t0, window_size):
            items = buckets[w]
            base_vols.append(len(items))
            base_negs.append(sum(1 for _, _, np_ in items if np_ >= NEGATIVE_PROB_THRESHOLD) / len(items))

    baseline = BaselineStats(
        mean_vol=float(np.mean(base_vols)) if base_vols else 2.0,
        std_vol=max(1.0, float(np.std(base_vols))) if len(base_vols) >= 2 else 2.0,
        mean_neg=float(np.mean(base_negs)) if base_negs else 0.15,
        std_neg=max(0.05, float(np.std(base_negs))) if len(base_negs) >= 2 else 0.15,
    )

    # 5. Compute BCI per window and measure FP (baseline) vs Detection & Delay (incident)
    fp_windows = 0
    baseline_windows = 0
    incident_windows = 0
    first_alert_ts: Optional[datetime] = None
    peak_bci = 0.0
    peak_level = 0
    peak_base_bci = 0.0

    active_platforms = max(1, len({str(p.get("platform") or "news") for p in brand_posts}))
    t0_win = align_window_start(t0, window_size)
    for w in sorted_windows:
        items = buckets[w]
        vol = len(items)
        neg_share = sum(1 for _, _, np_ in items if np_ >= NEGATIVE_PROB_THRESHOLD) / vol
        n_high = sum(1 for _, crs_v, _ in items if crs_v >= HIGH_RISK_CRS_THRESHOLD)
        max_crs = max(crs_v for _, crs_v, _ in items)
        uniq_authors = len({p["author_id"] for p, _, _ in items})
        platforms = len({p["platform"] for p, _, _ in items})

        bci_res = compute_bci(
            volume=vol,
            neg_share=neg_share,
            n_high=n_high,
            max_crs=max_crs,
            unique_authors=uniq_authors,
            platform_count=platforms,
            baseline=baseline,
            active_platforms=active_platforms,
        )

        if w < t0_win:
            baseline_windows += 1
            peak_base_bci = max(peak_base_bci, bci_res.bci)
            if bci_res.level >= alert_level_threshold:
                fp_windows += 1
        else:
            incident_windows += 1
            if bci_res.bci > peak_bci:
                peak_bci = bci_res.bci
                peak_level = bci_res.level
            if bci_res.level >= alert_level_threshold and first_alert_ts is None:
                # Earliest article timestamp inside the first triggering window
                first_alert_ts = min(datetime.fromisoformat(str(p["created_at"])) for p, _, _ in items)

    delay_hours = round((first_alert_ts - t0).total_seconds() / 3600.0, 2) if first_alert_ts else None
    return {
        "incident_id": spec.incident_id,
        "title": spec.title,
        "brand_id": spec.brand_id,
        "total_collected": len(posts),
        "linked_posts": len(brand_posts),
        "baseline_windows": baseline_windows,
        "incident_windows": incident_windows,
        "baseline_mean_vol": round(baseline.mean_vol, 2),
        "baseline_mean_neg": round(baseline.mean_neg, 3),
        "detected": first_alert_ts is not None,
        "first_alert_utc": first_alert_ts.isoformat() if first_alert_ts else None,
        "delay_hours_vs_t0": delay_hours,
        "peak_bci": round(peak_bci, 2),
        "peak_level": peak_level,
        "baseline_peak_bci": round(peak_base_bci, 2),
        "false_positive_windows": fp_windows,
    }


def export_replay_jsonl(
    incidents: Tuple[IncidentSpec, ...] = DEFAULT_INCIDENTS,
    out_path: Path = DEFAULT_EXPORT_PATH,
) -> Path:
    """Export collected real incident records into one chronological JSONL for replay."""
    seen_ids = set()
    exported: List[Dict[str, object]] = []
    per_incident: Dict[str, int] = {}

    for spec in incidents:
        src_path = INCIDENTS_DIR / f"{spec.incident_id}.jsonl"
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing collected file: {src_path}. Run with --collect first.")
        count = 0
        with src_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                pid = str(record.get("post_id") or "")
                if pid and pid in seen_ids:
                    continue
                if pid:
                    seen_ids.add(pid)
                exported.append(record)
                count += 1
        per_incident[spec.incident_id] = count

    exported.sort(key=lambda x: str(x.get("created_at") or ""))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for record in exported:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Exported {len(exported)} real incident records -> {out_path}")
    for inc_id, cnt in per_incident.items():
        print(f"  - {inc_id}: {cnt} records")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true", help="Collect real Google News RSS timelines for default incidents.")
    parser.add_argument("--export", action="store_true", help="Export collected incidents to a single chronological JSONL for replay.")
    parser.add_argument("--export-path", default=str(DEFAULT_EXPORT_PATH), help="Output JSONL path for --export.")
    parser.add_argument("--validate", action="store_true", help="Replay collected incidents through EntityLinker + Classifier + CRS/BCI.")
    parser.add_argument("--backend", default="ensemble", help="Classifier backend: ensemble | phobert | tfidf_lr | tfidf_svm")
    parser.add_argument("--window", default="24h", choices=["60m", "24h"], help="BCI window size for replay.")
    parser.add_argument("--alert-level", type=int, default=2, help="Minimum BCI level to count as an alert (default: 2 Notice).")
    parser.add_argument("--news-reweight", action="store_true", help="Reallocate P weight (0.80*C + 0.20*S) for news articles without engagement metrics.")
    args = parser.parse_args()

    if args.collect:
        print("=== THU THẬP DỮ LIỆU SỰ CỐ THƯƠNG HIỆU THẬT (Google News RSS) ===")
        for spec in DEFAULT_INCIDENTS:
            collect_incident(spec)

    if args.export:
        print("\n=== XUẤT DỮ LIỆU SỰ CỐ THẬT ĐỂ REPLAY ===")
        export_replay_jsonl(DEFAULT_INCIDENTS, Path(args.export_path))

    if args.validate:
        print(f"\n=== KIỂM CHỨNG CRS/BCI TRÊN {len(DEFAULT_INCIDENTS)} SỰ CỐ THẬT (backend={args.backend}, window={args.window}) ===")
        rows = [json.loads(l) for l in REGISTRY_PATH.open(encoding="utf-8") if l.strip()]
        registry = BrandRegistry.load_from_rows(rows)
        linker = MultilingualEntityLinker(registry=registry, use_ner=False, disambiguation_mode="semantic")
        classifier = get_classifier(backend=args.backend)

        results = []
        for spec in DEFAULT_INCIDENTS:
            res = validate_incident(
                spec, linker, classifier,
                window_size=args.window,
                alert_level_threshold=args.alert_level,
                news_reweight=args.news_reweight,
            )
            results.append(res)

        print(f"\n{'Sự cố':<44} | {'Bài':>4} | {'Cảnh báo':>8} | {'Trễ (h)':>7} | {'Đỉnh BCI':>10} | {'FP nền':>6}")
        print("-" * 96)
        for r in results:
            det = "CÓ" if r.get("detected") else "KHÔNG"
            dl = f"{r['delay_hours_vs_t0']:+.1f}h" if r.get("delay_hours_vs_t0") is not None else "N/A"
            pk = f"{r.get('peak_bci', 0):.1f} (L{r.get('peak_level', 0)})"
            fp = f"{r.get('false_positive_windows', 0)}/{r.get('baseline_windows', 0)}"
            print(f"{r['title'][:44]:<44} | {r.get('linked_posts', 0):>4} | {det:>8} | {dl:>7} | {pk:>10} | {fp:>6}")

        out_json = INCIDENTS_DIR / "validation_results.json"
        out_json.write_text(
            json.dumps({"backend": args.backend, "window": args.window, "incidents": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nĐã lưu kết quả kiểm chứng chi tiết tại: {out_json}")

    if not args.collect and not args.export and not args.validate:
        parser.print_help()


if __name__ == "__main__":
    main()
