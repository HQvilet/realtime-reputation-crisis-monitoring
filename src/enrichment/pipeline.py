"""NER + LLM automatic brand discovery, sanitization, and registration pipeline."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Set

from src.config.settings import Settings, settings as default_settings
from src.enrichment.llm_client import LLMBrandEnricher
from src.processing.brand_registry import BrandRegistry
from src.processing.text_normalizer import remove_vietnamese_accents
from src.storage.repositories import BrandCandidateRepository, BrandRegistryRepository

logger = logging.getLogger(__name__)

SHORT_ALIAS_MAX_LEN = 3


def slugify_brand_id(text: str) -> str:
    """Convert any brand name into a clean lowercase ASCII snake_case brand_id."""
    ascii_text = remove_vietnamese_accents(text or "").lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_text).strip("_")
    return slug[:64]


def _collect_existing_patterns(
    existing_registry: Optional[BrandRegistry], *, exclude_brand_id: str = ""
) -> Set[str]:
    if existing_registry is None:
        return set()
    taken: Set[str] = set()
    for brand in existing_registry.all_brands():
        if exclude_brand_id and brand.brand_id == exclude_brand_id:
            continue
        taken.add(brand.brand_id.lower())
        taken.add(brand.canonical_name.lower())
        taken.add(remove_vietnamese_accents(brand.canonical_name).lower())
        for alias in brand.aliases:
            taken.add(alias.lower())
        for prod in brand.products:
            taken.add(prod.lower())
        for dom in brand.domains:
            taken.add(dom.lower())
        for amb in brand.ambiguous_aliases:
            taken.add(amb.alias.lower())
    return taken


def find_existing_brand_collision(
    payload: Dict[str, Any], existing_registry: Optional[BrandRegistry]
) -> Optional[str]:
    """Return existing brand_id if the candidate clearly duplicates a registered brand."""
    if existing_registry is None:
        return None
    candidate_id = slugify_brand_id(
        str(payload.get("brand_id") or payload.get("canonical_name") or "")
    )
    if candidate_id and existing_registry.get(candidate_id) is not None:
        return candidate_id

    cand_canonical = str(payload.get("canonical_name") or "").strip().lower()
    cand_canonical_no_accent = remove_vietnamese_accents(cand_canonical)
    for brand in existing_registry.all_brands():
        b_canon = brand.canonical_name.strip().lower()
        if cand_canonical and (
            cand_canonical == b_canon
            or cand_canonical_no_accent == remove_vietnamese_accents(b_canon)
        ):
            return brand.brand_id
        if cand_canonical and cand_canonical in {a.lower() for a in brand.aliases}:
            return brand.brand_id
    return None


def sanitize_brand_payload(
    payload: Dict[str, Any],
    existing_registry: Optional[BrandRegistry] = None,
) -> Dict[str, Any]:
    """Validate, normalize, deduplicate, and de-conflict an LLM brand payload."""
    canonical_name = str(payload.get("canonical_name") or "").strip()
    raw_id = str(payload.get("brand_id") or canonical_name).strip()
    brand_id = slugify_brand_id(raw_id) or slugify_brand_id(canonical_name)

    taken_patterns = _collect_existing_patterns(
        existing_registry, exclude_brand_id=brand_id
    )

    def _clean_unique(items: List[str], *, strip_domains: bool = False) -> List[str]:
        seen: Set[str] = set()
        result: List[str] = []
        for raw in items or []:
            val = str(raw or "").strip().lower()
            if strip_domains:
                val = re.sub(r"^https?://", "", val).strip("/")
                val = re.sub(r"^www\.", "", val)
            if not val or val in seen or val in taken_patterns:
                continue
            seen.add(val)
            result.append(val)
        return result

    products = _clean_unique(payload.get("products") or [])
    domains = _clean_unique(payload.get("domains") or [], strip_domains=True)

    # Seed contextual cues for auto-demoted short aliases
    default_cues: List[str] = []
    for cue in products[:5] + domains[:2]:
        if cue not in default_cues:
            default_cues.append(cue)
    if canonical_name:
        canon_lower = canonical_name.lower()
        if len(canon_lower) > SHORT_ALIAS_MAX_LEN and canon_lower not in default_cues:
            default_cues.append(canon_lower)

    ambiguous_map: Dict[str, Dict[str, Any]] = {}
    for item in payload.get("ambiguous_aliases") or []:
        if isinstance(item, dict):
            alias_val = str(item.get("alias") or "").strip().lower()
            cues = [
                str(c).strip().lower()
                for c in (item.get("contextual_cues") or [])
                if str(c).strip()
            ]
            min_cues = max(1, int(item.get("min_cues_required", 1) or 1))
        elif isinstance(item, str):
            alias_val = item.strip().lower()
            cues = []
            min_cues = 1
        else:
            continue

        if not alias_val or alias_val in taken_patterns:
            continue
        ambiguous_map[alias_val] = {
            "alias": alias_val,
            "contextual_cues": list(dict.fromkeys(cues or default_cues)),
            "min_cues_required": min_cues,
        }

    # Build aliases; automatically demote short aliases (<= 3 chars) to ambiguous_aliases
    raw_aliases = list(payload.get("aliases") or [])
    if canonical_name:
        no_accent_canon = remove_vietnamese_accents(canonical_name).lower().strip()
        if no_accent_canon and no_accent_canon != canonical_name.lower().strip():
            raw_aliases.append(no_accent_canon)

    safe_aliases: List[str] = []
    seen_aliases: Set[str] = set()
    for raw in raw_aliases:
        val = str(raw or "").strip().lower()
        if not val or val in seen_aliases or val in taken_patterns:
            continue
        seen_aliases.add(val)
        if len(val) <= SHORT_ALIAS_MAX_LEN:
            if val not in ambiguous_map:
                ambiguous_map[val] = {
                    "alias": val,
                    "contextual_cues": list(default_cues),
                    "min_cues_required": 1,
                }
        elif val not in ambiguous_map:
            safe_aliases.append(val)

    target_languages = [
        str(lang).strip().lower()
        for lang in (payload.get("target_languages") or ["vi", "en"])
        if str(lang).strip()
    ] or ["vi", "en"]

    return {
        "brand_id": brand_id,
        "canonical_name": canonical_name,
        "aliases": safe_aliases,
        "products": products,
        "domains": domains,
        "ambiguous_aliases": list(ambiguous_map.values()),
        "target_languages": list(dict.fromkeys(target_languages)),
        "description": str(payload.get("description") or "").strip(),
        "is_active": True,
    }


class AutoBrandDiscoveryPipeline:
    """Orchestrates NER candidate enrichment, validation, and brand_registry registration."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        llm_client: Optional[LLMBrandEnricher] = None,
        candidate_repo: Any = BrandCandidateRepository,
        registry_repo: Any = BrandRegistryRepository,
    ) -> None:
        self.settings = settings or default_settings
        self.llm_client = llm_client or LLMBrandEnricher.from_settings(self.settings)
        self.candidate_repo = candidate_repo
        self.registry_repo = registry_repo

    def _load_registry(self) -> BrandRegistry:
        rows = self.registry_repo.list_active_brands()
        return BrandRegistry.load_from_rows(rows)

    def enrich_candidate(
        self,
        display_name: str,
        sample_contexts: Optional[List[str]] = None,
        *,
        existing_registry: Optional[BrandRegistry] = None,
    ) -> Dict[str, Any]:
        """Enrich a single candidate name via LLM and sanitize the resulting payload."""
        raw = self.llm_client.enrich_brand(display_name, sample_contexts or [])
        result = dict(raw)
        if raw.get("is_brand"):
            sanitized = sanitize_brand_payload(raw, existing_registry=existing_registry)
            result["sanitized_brand"] = sanitized
            result["collision_brand_id"] = find_existing_brand_collision(
                sanitized, existing_registry
            )
        else:
            result["sanitized_brand"] = None
            result["collision_brand_id"] = None
        return result

    def run_once(
        self,
        *,
        limit: int = 20,
        min_mentions: Optional[int] = None,
        min_posts: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Process pending ``brand_candidates`` rows once and return execution summary."""
        min_m = (
            int(min_mentions)
            if min_mentions is not None
            else self.settings.brand_discovery_min_mentions
        )
        min_p = (
            int(min_posts)
            if min_posts is not None
            else self.settings.brand_discovery_min_posts
        )
        pending = self.candidate_repo.list_pending_enrichment(
            min_mentions=min_m,
            min_posts=min_p,
            limit=limit,
        )
        summary: Dict[str, Any] = {
            "processed": 0,
            "auto_registered": [],
            "enriched": [],
            "rejected": [],
            "errors": [],
        }
        if not pending:
            return summary

        registry = self._load_registry()

        for row in pending:
            norm_name = str(row["normalized_name"])
            display_name = str(row.get("display_name") or norm_name)
            contexts = row.get("sample_contexts") or []
            if isinstance(contexts, str):
                contexts = [contexts]

            try:
                enriched = self.enrich_candidate(
                    display_name, contexts, existing_registry=registry
                )
            except Exception as exc:
                logger.warning("LLM enrichment failed for %r: %s", display_name, exc)
                summary["errors"].append({"candidate": norm_name, "error": str(exc)})
                continue

            summary["processed"] += 1
            confidence = float(enriched.get("confidence", 0.0))
            llm_model = str(enriched.get("llm_model") or self.llm_client.model)

            if not enriched.get("is_brand"):
                reason = enriched.get("reason") or "Classified as non-brand by LLM"
                self.candidate_repo.save_enrichment_result(
                    normalized_name=norm_name,
                    status="rejected",
                    llm_model=llm_model,
                    confidence=confidence,
                    enriched_payload=enriched,
                    rejection_reason=reason,
                )
                summary["rejected"].append(norm_name)
                continue

            collision_id = enriched.get("collision_brand_id")
            if collision_id:
                reason = f"Already monitored under brand_id='{collision_id}'"
                self.candidate_repo.save_enrichment_result(
                    normalized_name=norm_name,
                    status="rejected",
                    llm_model=llm_model,
                    confidence=confidence,
                    enriched_payload=enriched.get("sanitized_brand"),
                    registered_brand_id=collision_id,
                    rejection_reason=reason,
                )
                summary["rejected"].append(norm_name)
                continue

            sanitized = enriched["sanitized_brand"]
            if not sanitized.get("brand_id") or not sanitized.get("canonical_name"):
                self.candidate_repo.save_enrichment_result(
                    normalized_name=norm_name,
                    status="rejected",
                    llm_model=llm_model,
                    confidence=confidence,
                    enriched_payload=sanitized,
                    rejection_reason="Incomplete brand_id or canonical_name from LLM",
                )
                summary["rejected"].append(norm_name)
                continue

            should_auto_register = (
                self.settings.brand_auto_register_enabled
                and confidence >= self.settings.brand_auto_register_min_confidence
            )
            if should_auto_register:
                self.registry_repo.upsert_brand(sanitized)
                self.candidate_repo.save_enrichment_result(
                    normalized_name=norm_name,
                    status="auto_registered",
                    llm_model=llm_model,
                    confidence=confidence,
                    enriched_payload=sanitized,
                    registered_brand_id=sanitized["brand_id"],
                )
                # Refresh in-memory registry so subsequent candidates in the same batch see it
                registry = self._load_registry()
                summary["auto_registered"].append(sanitized["brand_id"])
            else:
                self.candidate_repo.save_enrichment_result(
                    normalized_name=norm_name,
                    status="enriched",
                    llm_model=llm_model,
                    confidence=confidence,
                    enriched_payload=sanitized,
                )
                summary["enriched"].append(norm_name)

        return summary

    def discover_from_text(
        self,
        text: str,
        *,
        auto_register: bool = False,
        dry_run: bool = False,
        use_ner: bool = True,
    ) -> Dict[str, Any]:
        """Run Entity Linker (with Tier-4 NER) on ad-hoc text and enrich discovered orgs."""
        from src.processing.entity_linker import MultilingualEntityLinker

        registry = self._load_registry()
        linker = MultilingualEntityLinker(
            registry=registry,
            use_ner=use_ner,
            enable_tier1=self.settings.entity_linking_tier1_enabled,
        )
        link_result = linker.link_entities({"post_id": "cli_adhoc", "text": text})
        enriched_items: List[Dict[str, Any]] = []

        for mention in link_result.unknown_mentions:
            display_name = mention["display_name"]
            norm_name = mention["normalized_name"]
            context = mention.get("context") or text[:300]
            enriched = self.enrich_candidate(
                display_name, [context], existing_registry=registry
            )
            action = "dry_run"
            if not dry_run:
                self.candidate_repo.upsert_discovered_batch(
                    [
                        {
                            "normalized_name": norm_name,
                            "display_name": display_name,
                            "post_id": "cli_adhoc",
                            "context": context,
                        }
                    ]
                )
                sanitized = enriched.get("sanitized_brand")
                if not enriched.get("is_brand"):
                    action = "rejected"
                    self.candidate_repo.save_enrichment_result(
                        normalized_name=norm_name,
                        status="rejected",
                        llm_model=enriched.get("llm_model"),
                        confidence=float(enriched.get("confidence", 0.0)),
                        enriched_payload=enriched,
                        rejection_reason=enriched.get("reason") or "Non-brand",
                    )
                elif enriched.get("collision_brand_id"):
                    action = "already_registered"
                    self.candidate_repo.save_enrichment_result(
                        normalized_name=norm_name,
                        status="rejected",
                        llm_model=enriched.get("llm_model"),
                        confidence=float(enriched.get("confidence", 0.0)),
                        enriched_payload=sanitized,
                        registered_brand_id=enriched["collision_brand_id"],
                        rejection_reason=f"Already monitored as {enriched['collision_brand_id']}",
                    )
                elif (
                    auto_register
                    and sanitized
                    and float(enriched.get("confidence", 0.0))
                    >= self.settings.brand_auto_register_min_confidence
                ):
                    action = "auto_registered"
                    self.registry_repo.upsert_brand(sanitized)
                    self.candidate_repo.save_enrichment_result(
                        normalized_name=norm_name,
                        status="auto_registered",
                        llm_model=enriched.get("llm_model"),
                        confidence=float(enriched.get("confidence", 0.0)),
                        enriched_payload=sanitized,
                        registered_brand_id=sanitized["brand_id"],
                    )
                    registry = self._load_registry()
                else:
                    action = "enriched"
                    self.candidate_repo.save_enrichment_result(
                        normalized_name=norm_name,
                        status="enriched",
                        llm_model=enriched.get("llm_model"),
                        confidence=float(enriched.get("confidence", 0.0)),
                        enriched_payload=sanitized,
                    )

            enriched_items.append(
                {
                    "candidate": display_name,
                    "normalized_name": norm_name,
                    "action": action,
                    "result": enriched,
                }
            )

        return {
            "known_brands": link_result.auto_linked_brands,
            "unknown_mentions": link_result.unknown_mentions,
            "enriched": enriched_items,
        }

    def approve_candidate(self, normalized_name: str) -> Dict[str, Any]:
        """Approve a candidate, upserting its enriched profile into ``brand_registry``."""
        row = self.candidate_repo.get_candidate(normalized_name)
        if not row:
            raise ValueError(f"Brand candidate not found: {normalized_name!r}")

        payload = row.get("enriched_payload")
        if not isinstance(payload, dict) or not payload.get("canonical_name"):
            raise ValueError(
                f"Candidate {normalized_name!r} has no valid enriched_payload; run enrichment first."
            )

        registry = self._load_registry()
        sanitized = sanitize_brand_payload(payload, existing_registry=registry)
        if not sanitized.get("brand_id"):
            raise ValueError(f"Could not derive brand_id for candidate {normalized_name!r}")

        self.registry_repo.upsert_brand(sanitized)
        self.candidate_repo.save_enrichment_result(
            normalized_name=normalized_name,
            status="approved",
            llm_model=row.get("llm_model"),
            confidence=float(row.get("enrichment_confidence") or 1.0),
            enriched_payload=sanitized,
            registered_brand_id=sanitized["brand_id"],
            rejection_reason=None,
        )
        return sanitized

    def reject_candidate(
        self, normalized_name: str, reason: str = "Rejected by operator"
    ) -> None:
        """Mark a candidate as rejected."""
        row = self.candidate_repo.get_candidate(normalized_name)
        if not row:
            raise ValueError(f"Brand candidate not found: {normalized_name!r}")
        self.candidate_repo.save_enrichment_result(
            normalized_name=normalized_name,
            status="rejected",
            llm_model=row.get("llm_model"),
            confidence=float(row.get("enrichment_confidence") or 0.0),
            enriched_payload=row.get("enriched_payload"),
            registered_brand_id=row.get("registered_brand_id"),
            rejection_reason=reason,
        )
