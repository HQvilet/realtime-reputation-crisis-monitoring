"""Post-level text analysis pipeline.

Combines three stages that were previously documented but not wired together:

1. Entity linking (``MultilingualEntityLinker``) -> which brands are mentioned.
2. Phase-B ONNX classifier -> sentiment / emotion / crisis / spam probabilities.
3. CRS scoring -> per-brand risk score with gating and hard-floor rules.

The result is a single JSON document per post (``text_analysis_json``) that the
Spark job persists into ``posts_scored``. A small CLI at the bottom of the file
runs the same pipeline on a JSONL file without Kafka, Spark or Postgres:

    python -m src.processing.post_analysis \
        --input data/samples/news_ingestion_test.jsonl \
        --output data/processed/analyzed.jsonl --no-linking
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.config import settings
from src.processing.crisis_classifier import (
    ClassificationResult,
    CrisisClassifier,
    get_classifier,
    model_files_present,
)
from src.processing.duplicate_detector import (
    DuplicateMatch,
    MinHashDuplicateDetector,
)
from src.scoring.crs import (
    ActivatedCrisis,
    CRSResult,
    activate_crisis_types,
    author_reach,
    compute_crs,
    crisis_payload,
    load_industry_multipliers,
    resolve_thresholds,
    severity_topic as compute_severity_topic,
)
from src.scoring.propagation import (
    PropagationMetrics,
    compute_propagation_metrics,
)

logger = logging.getLogger(__name__)


@dataclass
class ScoredPost:
    """Flat view of one analyzed post, ready for Spark/JSONL output."""

    linked: Dict[str, Any]
    classification: ClassificationResult
    activated: List[ActivatedCrisis]
    severity: float
    brand_crs: Dict[str, CRSResult]
    is_duplicate: bool = False
    cluster_id: Optional[str] = None
    engagement_snapshot: Optional[Dict[str, Any]] = None

    def analysis(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model_version": self.classification.model_version,
            "sentiment_label": self.classification.sentiment_label,
            "sentiment_probs": {
                key: round(float(value), 6)
                for key, value in self.classification.sentiment_probs.items()
            },
            "neg_prob": round(float(self.classification.neg_prob), 6),
            "emotion_probs": {
                key: round(float(value), 6)
                for key, value in self.classification.emotion_probs.items()
            },
            "top_emotion": self.classification.top_emotion,
            "crisis_probs": {
                key: round(float(value), 6)
                for key, value in self.classification.crisis_probs.items()
            },
            "top_crisis": self.classification.top_crisis,
            "spam_prob": round(float(self.classification.spam_prob), 6),
            "is_duplicate": bool(self.is_duplicate),
            "cluster_id": self.cluster_id,
            "crisis_type": crisis_payload(self.activated),
            "severity_topic": float(self.severity),
            "brands": {
                brand_id: result.as_dict()
                for brand_id, result in self.brand_crs.items()
            },
        }
        if self.engagement_snapshot is not None:
            payload["engagement_snapshot"] = self.engagement_snapshot
        return payload

    def analysis_json(self) -> str:
        return json.dumps(self.analysis(), ensure_ascii=False)

    def flat_row(self) -> Dict[str, Any]:
        """Linked post + ``text_analysis_json`` (Spark output schema)."""
        row = dict(self.linked)
        row["text_analysis_json"] = self.analysis_json()
        return row


class PostAnalyzer:
    """Reusable analyzer (one per process / Spark worker)."""

    def __init__(
        self,
        *,
        linker: Any = None,
        classifier: Optional[CrisisClassifier] = None,
        thresholds: Optional[Mapping[str, float]] = None,
        use_linking: bool = True,
        default_brand_id: Optional[str] = None,
        use_dedup: Optional[bool] = None,
        duplicate_threshold: Optional[float] = None,
        default_industry_multiplier: Optional[float] = None,
        industry_multipliers: Optional[Mapping[str, float]] = None,
    ) -> None:
        self._linker = linker
        self._classifier = classifier
        self.thresholds = dict(thresholds) if thresholds else resolve_thresholds()
        self.use_linking = use_linking
        self.default_brand_id = (
            default_brand_id.strip().lower() if default_brand_id else None
        )
        self.use_dedup = (
            settings.duplicate_detection_enabled if use_dedup is None else bool(use_dedup)
        )
        self.duplicate_threshold = (
            settings.duplicate_similarity_threshold
            if duplicate_threshold is None
            else float(duplicate_threshold)
        )
        loaded_default, loaded_map = load_industry_multipliers(
            settings.scoring_overrides_path
        )
        self.default_industry_multiplier = (
            loaded_default
            if default_industry_multiplier is None
            else max(0.0, float(default_industry_multiplier))
        )
        self.industry_multipliers = (
            {str(k).strip().lower(): max(0.0, float(v)) for k, v in industry_multipliers.items()}
            if industry_multipliers is not None
            else loaded_map
        )

    @property
    def linker(self):
        if not self.use_linking:
            return None
        if self._linker is None:
            from src.processing.entity_linker import MultilingualEntityLinker

            self._linker = MultilingualEntityLinker()
        return self._linker

    @property
    def classifier(self) -> CrisisClassifier:
        if self._classifier is None:
            self._classifier = get_classifier(settings.phase_b_model_dir)
        return self._classifier

    def _prepare(self, payload: Mapping[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Validate the raw payload and run entity linking."""
        # Imported lazily to keep standalone scoring usable without the
        # ingestion stack installed.
        from src.streaming.spark_job import decode_raw_mention, link_raw_mention

        decoded = decode_raw_mention(json.dumps(dict(payload), ensure_ascii=False))
        if self.use_linking:
            linked = link_raw_mention(decoded, self.linker)
        else:
            linked = _linked_without_entities(decoded)
        return decoded, linked

    def _score(
        self,
        decoded: Mapping[str, Any],
        linked: Mapping[str, Any],
        classification: ClassificationResult,
        *,
        propagation: Optional[PropagationMetrics] = None,
        duplicate_match: Optional[DuplicateMatch] = None,
    ) -> ScoredPost:
        """Turn one classification into activated labels + per-brand CRS."""
        from src.streaming.spark_job import _parse_utc_timestamp

        activated = activate_crisis_types(classification.crisis_probs, self.thresholds)
        severity = compute_severity_topic(activated)

        reach = author_reach(decoded.get("followers"))
        verified_raw = decoded.get("verified")
        verified = bool(verified_raw) if verified_raw is not None else False
        likes = int(decoded.get("likes") or 0)
        comments = int(decoded.get("comments") or 0)
        shares = int(decoded.get("shares") or 0)
        followers = decoded.get("followers")

        if propagation is None:
            scraped_at = _parse_utc_timestamp(decoded["scraped_at"], "scraped_at")
            created_at = _parse_utc_timestamp(decoded["created_at"], "created_at")
            propagation = compute_propagation_metrics(
                likes=likes,
                comments=comments,
                shares=shares,
                scraped_at=scraped_at,
                created_at=created_at,
            )

        is_duplicate = duplicate_match.is_duplicate if duplicate_match else False
        cluster_id = duplicate_match.cluster_id if duplicate_match else None

        links = json.loads(linked.get("entity_links_json") or "[]")
        brand_ids = [link.get("brand_id") for link in links if link.get("brand_id")]
        if not brand_ids and self.default_brand_id:
            brand_ids = [self.default_brand_id]

        brand_crs: Dict[str, CRSResult] = {}
        for brand_id in brand_ids:
            bid = str(brand_id)
            multiplier = self.industry_multipliers.get(
                bid.lower(), self.default_industry_multiplier
            )
            brand_crs[bid] = compute_crs(
                neg_prob=classification.neg_prob,
                anger_prob=classification.emotion_probs.get("anger", 0.0),
                disgust_prob=classification.emotion_probs.get("disgust", 0.0),
                severity=severity,
                source_reach=reach,
                verified=verified,
                velocity_norm=propagation.velocity_norm,
                acceleration_norm=propagation.acceleration_norm,
                engagement_norm=propagation.engagement_norm,
                has_velocity=propagation.has_velocity,
                has_acceleration=propagation.has_acceleration,
                industry_multiplier=multiplier,
                spam_prob=classification.spam_prob,
                is_duplicate=is_duplicate,
            )

        snapshot = {
            "likes": max(0, likes),
            "comments": max(0, comments),
            "shares": max(0, shares),
            "followers": int(followers) if followers is not None else None,
            "verified": bool(verified_raw) if verified_raw is not None else None,
            "velocity": float(propagation.velocity),
            "acceleration": float(propagation.acceleration),
        }

        return ScoredPost(
            linked=dict(linked),
            classification=classification,
            activated=activated,
            severity=severity,
            brand_crs=brand_crs,
            is_duplicate=is_duplicate,
            cluster_id=cluster_id,
            engagement_snapshot=snapshot,
        )

    def analyze(self, payload: Mapping[str, Any]) -> ScoredPost:
        decoded, linked = self._prepare(payload)
        classification = self.classifier.classify_one(linked["text"])
        return self._score(decoded, linked, classification)

    def analyze_many(
        self,
        payloads: Sequence[Mapping[str, Any]],
        *,
        batch_size: int = 16,
        propagation_by_post: Optional[Mapping[str, PropagationMetrics]] = None,
        reference_posts: Sequence[Tuple[str, str]] = (),
    ) -> List[Optional[ScoredPost]]:
        """Analyze a batch, classifying all posts in as few ONNX calls as possible.

        A malformed payload or a failed link only drops that one post; the rest
        of the partition is still scored. Entries are ``None`` when a post could
        not be analyzed.
        """
        results: List[Optional[ScoredPost]] = [None] * len(payloads)
        prepared: List[tuple[int, Dict[str, Any], Dict[str, Any]]] = []
        for index, payload in enumerate(payloads):
            try:
                decoded, linked = self._prepare(payload)
            except Exception as exc:
                logger.warning(
                    "Skipped post %s: %s", payload.get("post_id"), exc
                )
                continue
            prepared.append((index, decoded, linked))

        if not prepared:
            return results

        dup_matches: Dict[str, DuplicateMatch] = {}
        if self.use_dedup:
            detector = MinHashDuplicateDetector(threshold=self.duplicate_threshold)
            if reference_posts:
                detector.seed_reference_posts(reference_posts)
            dup_matches = detector.detect_batch(
                [linked for _, _, linked in prepared]
            )

        classifications = self.classifier.classify(
            [linked["text"] for _, _, linked in prepared],
            batch_size=batch_size,
        )
        for (index, decoded, linked), classification in zip(
            prepared, classifications
        ):
            try:
                pid = str(decoded.get("post_id") or "")
                results[index] = self._score(
                    decoded,
                    linked,
                    classification,
                    propagation=(
                        propagation_by_post.get(pid)
                        if propagation_by_post is not None
                        else None
                    ),
                    duplicate_match=dup_matches.get(pid),
                )
            except Exception as exc:
                logger.warning(
                    "Scoring failed for post %s: %s", decoded.get("post_id"), exc
                )
        return results


def _linked_without_entities(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Minimal row used by the CLI when entity linking is disabled."""
    return {
        "post_id": payload["post_id"],
        "platform": payload["platform"],
        "url": payload.get("url") or "",
        "text": payload["text"],
        "clean_text": payload["text"],
        "author_id": payload.get("author_id"),
        "author_name": payload.get("author_name"),
        "lang": payload.get("lang") or "vi",
        "brand_query": payload.get("brand_query") or "",
        "created_at": payload["created_at"],
        "scraped_at": payload["scraped_at"],
        "is_truncated": bool(payload.get("is_truncated", False)),
        "entity_links_json": "[]",
    }


_analyzer: Optional[PostAnalyzer] = None


def get_analyzer() -> PostAnalyzer:
    """Process-wide analyzer used by the Spark job."""
    global _analyzer
    if _analyzer is None:
        _analyzer = PostAnalyzer(
            thresholds=resolve_thresholds(
                settings.crisis_threshold_default,
                settings.crisis_threshold_sensitive,
            ),
        )
    return _analyzer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _iter_payloads(path: Path) -> Iterable[Mapping[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("%s:%d skipped (%s)", path, line_number, exc)
                continue
            if isinstance(payload, dict):
                yield payload
            else:
                logger.warning("%s:%d skipped (not a JSON object)", path, line_number)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run entity linking + Phase-B classification + CRS on JSONL."
    )
    parser.add_argument("--input", required=True, help="raw_mentions JSONL file")
    parser.add_argument("--output", required=True, help="scored JSONL output path")
    parser.add_argument("--limit", type=int, default=0, help="max posts (0 = all)")
    parser.add_argument(
        "--model-dir",
        default=settings.phase_b_model_dir,
        help="directory with crisis_model_int8.onnx + phase_b_config.json",
    )
    parser.add_argument("--no-linking", action="store_true", help="skip entity linking")
    parser.add_argument(
        "--brand-id",
        default=None,
        help="brand to score when --no-linking leaves no linked brands",
    )
    parser.add_argument("--no-calibration", action="store_true", help="disable isotonic calibrators")
    parser.add_argument("--threshold-default", type=float, default=None)
    parser.add_argument("--threshold-sensitive", type=float, default=None)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="posts per ONNX inference batch",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if not model_files_present(args.model_dir):
        print(
            f"Phase-B artifacts not found in {args.model_dir}",
            file=sys.stderr,
        )
        return 2

    classifier = CrisisClassifier(
        args.model_dir,
        use_calibrators=not args.no_calibration,
    )
    analyzer = PostAnalyzer(
        classifier=classifier,
        thresholds=resolve_thresholds(
            args.threshold_default, args.threshold_sensitive
        ),
        use_linking=not args.no_linking,
        default_brand_id=args.brand_id,
    )

    source = Path(args.input)
    if not source.is_file():
        print(f"Input not found: {source}", file=sys.stderr)
        return 2

    processed = 0
    failed = 0
    crisis_counter: Dict[str, int] = {}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as handle:

        def flush(batch: Sequence[Mapping[str, Any]]) -> None:
            nonlocal processed, failed
            for payload, scored in zip(batch, analyzer.analyze_many(batch)):
                if scored is None:
                    failed += 1
                    continue
                handle.write(
                    json.dumps(scored.flat_row(), ensure_ascii=False) + "\n"
                )
                processed += 1
                for label in scored.activated:
                    crisis_counter[label.crisis_type] = (
                        crisis_counter.get(label.crisis_type, 0) + 1
                    )

        batch: List[Mapping[str, Any]] = []
        read = 0
        for payload in _iter_payloads(source):
            if args.limit and read >= args.limit:
                break
            batch.append(payload)
            read += 1
            if len(batch) >= max(1, args.batch_size):
                flush(batch)
                batch = []
        if batch:
            flush(batch)

    print(
        json.dumps(
            {
                "processed": processed,
                "failed": failed,
                "output": str(output_path),
                "crisis_type_counts": dict(
                    sorted(crisis_counter.items(), key=lambda item: -item[1])
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if processed else 3


if __name__ == "__main__":
    raise SystemExit(main())
