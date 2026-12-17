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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.config import settings
from src.models.target_sentiment import TargetSentimentFormatter
from src.processing.aspect_extractor import AspectExtractor, AspectMention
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
from src.processing.topic_extractor import TopicExtractor, TopicItem
from src.scoring.crs import (
    ActivatedCrisis,
    CRSResult,
    activate_crisis_types,
    author_reach,
    compute_crs,
    crisis_payload,
    resolve_thresholds,
    severity_topic as compute_severity_topic,
)
from src.scoring.propagation import (
    PropagationMetrics,
    compute_propagation_metrics,
)

logger = logging.getLogger(__name__)


@dataclass
class BrandAnalysis:
    """Target-dependent classification, aspects, topics and CRS for one brand."""

    brand_id: str
    classification: ClassificationResult
    activated: List[ActivatedCrisis]
    severity: float
    crs: CRSResult
    aspects: List[AspectMention] = field(default_factory=list)
    topics: List[TopicItem] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.crs.as_dict())
        payload.update(
            {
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
                "crisis_type": crisis_payload(self.activated),
                "severity_topic": float(self.severity),
                "aspects": [item.as_dict() for item in self.aspects],
                "topics": [item.as_dict() for item in self.topics],
            }
        )
        return payload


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
    aspects: List[AspectMention] = field(default_factory=list)
    topics: List[TopicItem] = field(default_factory=list)
    brand_analyses: Dict[str, BrandAnalysis] = field(default_factory=dict)

    def analysis(self) -> Dict[str, Any]:
        brands_payload: Dict[str, Any] = {}
        for brand_id, result in self.brand_crs.items():
            if brand_id in self.brand_analyses:
                brands_payload[brand_id] = self.brand_analyses[brand_id].as_dict()
            else:
                brands_payload[brand_id] = result.as_dict()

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
            "aspects": [item.as_dict() for item in self.aspects],
            "topics": [item.as_dict() for item in self.topics],
            "brands": brands_payload,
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
        aspect_extractor: Optional[AspectExtractor] = None,
        topic_extractor: Optional[TopicExtractor] = None,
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
        self.aspect_extractor = aspect_extractor or AspectExtractor()
        self.topic_extractor = topic_extractor or TopicExtractor()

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

    @staticmethod
    def _extract_target_specs(
        linked: Mapping[str, Any],
    ) -> List[Tuple[str, str, str, bool, str]]:
        """Return ``(brand_id, role, target_text, is_multi_brand, canonical_name)``."""
        links = json.loads(linked.get("entity_links_json") or "[]")
        specs: List[Tuple[str, str, str, bool, str]] = []
        fallback_text = str(linked.get("text") or "")
        multi = len(links) > 1
        for link in links:
            brand_id = link.get("brand_id")
            if not brand_id:
                continue
            role = str(link.get("role") or "primary")
            target_text = str(link.get("target_text") or "").strip() or fallback_text
            is_multi = bool(link.get("is_multi_brand", multi))
            canonical = str(link.get("canonical_name") or brand_id)
            specs.append((str(brand_id), role, target_text, is_multi, canonical))
        return specs

    def _score(
        self,
        decoded: Mapping[str, Any],
        linked: Mapping[str, Any],
        classification: ClassificationResult,
        *,
        brand_classifications: Optional[Mapping[str, ClassificationResult]] = None,
        brand_target_texts: Optional[Mapping[str, str]] = None,
        post_aspects: Optional[List[AspectMention]] = None,
        post_topics: Optional[List[TopicItem]] = None,
        brand_aspects_map: Optional[Mapping[str, List[AspectMention]]] = None,
        brand_topics_map: Optional[Mapping[str, List[TopicItem]]] = None,
        propagation: Optional[PropagationMetrics] = None,
        duplicate_match: Optional[DuplicateMatch] = None,
    ) -> ScoredPost:
        """Turn classifications into activated labels, aspects, topics + per-brand CRS."""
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
        brand_ids = [str(link["brand_id"]) for link in links if link.get("brand_id")]
        if not brand_ids and self.default_brand_id:
            brand_ids = [self.default_brand_id]

        raw_text = str(linked.get("text") or "")
        resolved_post_aspects = (
            list(post_aspects)
            if post_aspects is not None
            else self.aspect_extractor.extract(
                raw_text, default_sentiment=classification.sentiment_label
            )
        )
        resolved_post_topics = (
            list(post_topics)
            if post_topics is not None
            else self.topic_extractor.extract_one(
                raw_text,
                activated_crises=activated,
                aspects=resolved_post_aspects,
            )
        )

        brand_crs: Dict[str, CRSResult] = {}
        brand_analyses: Dict[str, BrandAnalysis] = {}
        for bid in brand_ids:
            b_cls = (
                brand_classifications.get(bid)
                if brand_classifications and bid in brand_classifications
                else classification
            )
            b_activated = activate_crisis_types(b_cls.crisis_probs, self.thresholds)
            b_severity = compute_severity_topic(b_activated)
            b_crs = compute_crs(
                neg_prob=b_cls.neg_prob,
                anger_prob=b_cls.emotion_probs.get("anger", 0.0),
                disgust_prob=b_cls.emotion_probs.get("disgust", 0.0),
                severity=b_severity,
                source_reach=reach,
                verified=verified,
                velocity_norm=propagation.velocity_norm,
                acceleration_norm=propagation.acceleration_norm,
                engagement_norm=propagation.engagement_norm,
                has_velocity=propagation.has_velocity,
                has_acceleration=propagation.has_acceleration,
            )
            brand_crs[bid] = b_crs

            target_text = (
                brand_target_texts.get(bid)
                if brand_target_texts and bid in brand_target_texts
                else None
            )
            if brand_aspects_map is not None and bid in brand_aspects_map:
                b_aspects = list(brand_aspects_map[bid])
            elif target_text:
                b_aspects = self.aspect_extractor.extract(
                    raw_text,
                    target_text=target_text,
                    default_sentiment=b_cls.sentiment_label,
                    scope_to_entity=(len(brand_ids) > 1),
                )
            else:
                b_aspects = list(resolved_post_aspects)

            if brand_topics_map is not None and bid in brand_topics_map:
                b_topics = list(brand_topics_map[bid])
            else:
                b_topics = self.topic_extractor.extract_one(
                    raw_text,
                    activated_crises=b_activated,
                    aspects=b_aspects,
                )

            brand_analyses[bid] = BrandAnalysis(
                brand_id=bid,
                classification=b_cls,
                activated=b_activated,
                severity=b_severity,
                crs=b_crs,
                aspects=b_aspects,
                topics=b_topics,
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
            aspects=resolved_post_aspects,
            topics=resolved_post_topics,
            brand_analyses=brand_analyses,
        )

    def analyze(self, payload: Mapping[str, Any]) -> ScoredPost:
        decoded, linked = self._prepare(payload)
        target_specs = self._extract_target_specs(linked)
        if not target_specs:
            classification = self.classifier.classify_one(linked["text"])
            return self._score(decoded, linked, classification)

        texts = [
            TargetSentimentFormatter.extract_entity_context(
                target_text, is_multi_brand=is_multi
            )
            for _, _, target_text, is_multi, _ in target_specs
        ]
        classifications = self.classifier.classify(texts, batch_size=max(1, len(texts)))
        brand_cls: Dict[str, ClassificationResult] = {}
        brand_targets: Dict[str, str] = {}
        primary_cls: Optional[ClassificationResult] = None
        for (bid, role, target_text, _, _), cls_res in zip(target_specs, classifications):
            brand_cls[bid] = cls_res
            brand_targets[bid] = target_text
            if role == "primary" and primary_cls is None:
                primary_cls = cls_res
        if primary_cls is None:
            primary_cls = classifications[0]
        return self._score(
            decoded,
            linked,
            primary_cls,
            brand_classifications=brand_cls,
            brand_target_texts=brand_targets,
        )

    def analyze_many(
        self,
        payloads: Sequence[Mapping[str, Any]],
        *,
        batch_size: int = 16,
        propagation_by_post: Optional[Mapping[str, PropagationMetrics]] = None,
        reference_posts: Sequence[Tuple[str, str]] = (),
    ) -> List[Optional[ScoredPost]]:
        """Analyze a batch, classifying all target texts in as few ONNX calls as possible.

        For multi-brand posts, each linked brand's ``[E] ... [/E]`` target text
        is classified independently in the same batched ONNX call so brands in
        the same post receive target-dependent sentiment, aspects, topics and CRS.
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

        # Flatten all target contexts (1 per linked brand, or 1 raw text if unlinked)
        # so the entire micro-batch executes in a single ONNX classify() call.
        flat_texts: List[str] = []
        # Map each prepared post -> list of (brand_id | None, role, target_text, is_multi, canonical, flat_idx)
        post_slots: List[List[Tuple[Optional[str], str, str, bool, str, int]]] = []
        for _, _, linked in prepared:
            target_specs = self._extract_target_specs(linked)
            slots: List[Tuple[Optional[str], str, str, bool, str, int]] = []
            if target_specs:
                for bid, role, target_text, is_multi, canonical in target_specs:
                    context_text = TargetSentimentFormatter.extract_entity_context(
                        target_text, is_multi_brand=is_multi
                    )
                    slots.append((bid, role, target_text, is_multi, canonical, len(flat_texts)))
                    flat_texts.append(context_text)
            else:
                raw_text = str(linked.get("text") or "")
                slots.append((None, "primary", raw_text, False, "", len(flat_texts)))
                flat_texts.append(raw_text)
            post_slots.append(slots)

        flat_classifications = self.classifier.classify(
            flat_texts,
            batch_size=batch_size,
        )

        # Extract aspects per target slot and compute micro-batch TF-IDF topics.
        flat_raw_texts: List[str] = []
        flat_activated: List[List[ActivatedCrisis]] = []
        flat_aspects: List[List[AspectMention]] = []
        flat_excluded: List[List[str]] = []
        for (_, _, linked), slots in zip(prepared, post_slots):
            raw_text = str(linked.get("text") or "")
            for bid, _, target_text, is_multi, canonical, flat_idx in slots:
                cls_res = flat_classifications[flat_idx]
                activated = activate_crisis_types(cls_res.crisis_probs, self.thresholds)
                aspects = self.aspect_extractor.extract(
                    raw_text,
                    target_text=target_text if bid is not None else None,
                    default_sentiment=cls_res.sentiment_label,
                    scope_to_entity=is_multi,
                )
                flat_raw_texts.append(raw_text)
                flat_activated.append(activated)
                flat_aspects.append(aspects)
                flat_excluded.append([t for t in (bid, canonical) if t])

        flat_topics = self.topic_extractor.extract_batch(
            flat_raw_texts,
            activated_crises_list=flat_activated,
            aspects_list=flat_aspects,
            excluded_terms_list=flat_excluded,
        )

        for (index, decoded, linked), slots in zip(prepared, post_slots):
            try:
                pid = str(decoded.get("post_id") or "")
                brand_cls: Dict[str, ClassificationResult] = {}
                brand_targets: Dict[str, str] = {}
                brand_aspects: Dict[str, List[AspectMention]] = {}
                brand_topics: Dict[str, List[TopicItem]] = {}

                primary_idx: Optional[int] = None
                for bid, role, target_text, _, _, flat_idx in slots:
                    if bid is not None:
                        brand_cls[bid] = flat_classifications[flat_idx]
                        brand_targets[bid] = target_text
                        brand_aspects[bid] = flat_aspects[flat_idx]
                        brand_topics[bid] = flat_topics[flat_idx]
                    if role == "primary" and primary_idx is None:
                        primary_idx = flat_idx
                if primary_idx is None:
                    primary_idx = slots[0][5]

                results[index] = self._score(
                    decoded,
                    linked,
                    flat_classifications[primary_idx],
                    brand_classifications=brand_cls or None,
                    brand_target_texts=brand_targets or None,
                    post_aspects=flat_aspects[primary_idx],
                    post_topics=flat_topics[primary_idx],
                    brand_aspects_map=brand_aspects or None,
                    brand_topics_map=brand_topics or None,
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
    from src.streaming.spark_job import _coerce_author_field

    return {
        "post_id": payload["post_id"],
        "platform": payload["platform"],
        "url": payload.get("url") or "",
        "text": payload["text"],
        "clean_text": payload["text"],
        "author_id": _coerce_author_field(payload.get("author_id"), "id", "userName", "username"),
        "author_name": _coerce_author_field(
            payload.get("author_name"), "name", "userName", "username", "id"
        ),
        "lang": payload.get("lang") or "vi",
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
