"""Generate search queries dynamically from the PostgreSQL ``brand_registry`` table."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Sequence

logger = logging.getLogger(__name__)

CRISIS_TERMS_VI = '("lỗi" OR "lừa đảo" OR "khiếu nại" OR "triệu hồi" OR "phốt")'
CRISIS_TERMS_EN = "(recall OR defect OR complaint OR scam OR issue)"


def build_brand_queries(
    brands: Sequence[Mapping[str, Any]],
    *,
    query_mode: str = "brand_name",
    max_queries: int = 0,
) -> List[str]:
    """Build search query strings from active ``brand_registry`` canonical names."""
    mode = (query_mode or "brand_name").strip().lower()
    if mode not in {"brand_name", "brand_crisis"}:
        raise ValueError(
            f"Unsupported query_mode {query_mode!r}; expected 'brand_name' or 'brand_crisis'"
        )

    queries: List[str] = []
    for brand in brands:
        name = str(brand.get("canonical_name") or "").strip()
        if not name:
            continue
        if mode == "brand_name":
            queries.append(name)
            continue

        langs = [str(lang).lower() for lang in (brand.get("target_languages") or ["vi", "en"])]
        if "vi" in langs:
            queries.append(f'"{name}" {CRISIS_TERMS_VI}')
        if "en" in langs or not langs:
            queries.append(f'"{name}" {CRISIS_TERMS_EN}')

    deduped = list(dict.fromkeys(queries))
    return deduped[: max(1, int(max_queries))] if max_queries else deduped


def load_active_brand_queries(
    *,
    query_mode: str = "brand_name",
    max_queries: int = 0,
) -> List[str]:
    """Fetch active brands from PostgreSQL and return generated queries."""
    from src.storage.repositories import BrandRegistryRepository

    rows = BrandRegistryRepository.list_active_brands()
    return build_brand_queries(rows, query_mode=query_mode, max_queries=max_queries)


def apply_brand_queries_to_config(
    config: Mapping[str, Any],
    queries: Sequence[str],
) -> Dict[str, Any]:
    """Return a source config copy with dynamic queries injected for its adapter type."""
    updated = dict(config)
    if not queries:
        return updated

    adapter_type = str(updated.get("type", "")).lower()
    if adapter_type == "reddit":
        existing = [str(q).strip() for q in (updated.get("queries") or ()) if str(q).strip()]
        updated["queries"] = list(dict.fromkeys([*existing, *queries]))
    elif adapter_type == "apify":
        actor_input = dict(updated.get("actor_input") or {})
        platform = str(updated.get("platform", "")).lower()
        if "searchTerms" in actor_input or platform in {"twitter", "x"}:
            existing = [str(q).strip() for q in (actor_input.get("searchTerms") or ()) if str(q).strip()]
            actor_input["searchTerms"] = list(dict.fromkeys([*existing, *queries]))
        elif "categories" in actor_input or (platform == "facebook" and "searchQueries" not in actor_input):
            existing = [str(q).strip() for q in (actor_input.get("categories") or ()) if str(q).strip()]
            actor_input["categories"] = list(dict.fromkeys([*existing, *queries]))
        elif "searchQueries" in actor_input:
            existing = [str(q).strip() for q in (actor_input.get("searchQueries") or ()) if str(q).strip()]
            actor_input["searchQueries"] = list(dict.fromkeys([*existing, *queries]))
        elif "searches" in actor_input or platform == "reddit":
            existing = [str(q).strip() for q in (actor_input.get("searches") or ()) if str(q).strip()]
            actor_input["searches"] = list(dict.fromkeys([*existing, *queries]))
        updated["actor_input"] = actor_input

    return updated
