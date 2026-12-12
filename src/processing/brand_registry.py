"""Brand Registry management and catalog schema."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.processing.text_normalizer import remove_vietnamese_accents


@dataclass
class AmbiguousAlias:
    """Represents an ambiguous acronym or alias requiring contextual cues."""

    alias: str
    contextual_cues: List[str]
    min_cues_required: int = 1


@dataclass
class BrandEntity:
    """Full schema for a registered brand entity."""

    brand_id: str
    canonical_name: str
    aliases: List[str] = field(default_factory=list)
    products: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)
    ambiguous_aliases: List[AmbiguousAlias] = field(default_factory=list)
    target_languages: List[str] = field(default_factory=lambda: ["vi", "en"])
    description: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BrandEntity:
        amb_list = []
        for amb in data.get("ambiguous_aliases", []):
            if isinstance(amb, dict):
                amb_list.append(
                    AmbiguousAlias(
                        alias=amb.get("alias", "").lower().strip(),
                        contextual_cues=[c.lower().strip() for c in amb.get("contextual_cues", [])],
                        min_cues_required=amb.get("min_cues_required", 1),
                    )
                )
            elif isinstance(amb, str):
                amb_list.append(AmbiguousAlias(alias=amb.lower().strip(), contextual_cues=[]))

        return cls(
            brand_id=data["brand_id"].strip().lower(),
            canonical_name=data["canonical_name"].strip(),
            aliases=[a.strip().lower() for a in data.get("aliases", []) if a.strip()],
            products=[p.strip().lower() for p in data.get("products", []) if p.strip()],
            domains=[d.strip().lower() for d in data.get("domains", []) if d.strip()],
            ambiguous_aliases=amb_list,
            target_languages=data.get("target_languages", ["vi", "en"]),
            description=data.get("description", "").strip(),
        )

    def get_ambiguous_map(self) -> Dict[str, AmbiguousAlias]:
        return {item.alias: item for item in self.ambiguous_aliases}


class BrandRegistry:
    """Catalog of all monitored brands, providing indexing and fast pattern retrieval."""

    def __init__(self, brands: Optional[List[BrandEntity]] = None):
        self._brands: Dict[str, BrandEntity] = {}
        if brands:
            for b in brands:
                self._brands[b.brand_id] = b

    @classmethod
    def load_from_rows(cls, rows: List[Dict[str, Any]]) -> BrandRegistry:
        entities = [BrandEntity.from_dict(item) for item in rows]
        return cls(entities)

    @classmethod
    def load_from_db(cls) -> BrandRegistry:
        """Load active brands from the PostgreSQL ``brand_registry`` table."""
        from src.storage.repositories import BrandRegistryRepository

        rows = BrandRegistryRepository.list_active_brands()
        return cls.load_from_rows(rows)

    @classmethod
    def load_from_json(cls, file_path: str | Path) -> BrandRegistry:
        path = Path(file_path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.load_from_rows(data)

    @classmethod
    def load_from_jsonl(cls, file_path: str | Path) -> BrandRegistry:
        path = Path(file_path)
        entities = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entities.append(BrandEntity.from_dict(json.loads(line)))
        return cls(entities)

    def get(self, brand_id: str) -> Optional[BrandEntity]:
        return self._brands.get(brand_id.lower().strip())

    def all_brands(self) -> List[BrandEntity]:
        return list(self._brands.values())

    def __len__(self) -> int:
        return len(self._brands)

    def get_all_patterns(self) -> List[Tuple[str, str, str, bool]]:
        """Extract all searchable patterns for pattern matching.

        Returns:
            List[Tuple[pattern, brand_id, pattern_type, is_ambiguous]]:
                - pattern: text pattern to match
                - brand_id: canonical brand identifier
                - pattern_type: 'canonical' | 'alias' | 'product' | 'hashtag' | 'domain'
                - is_ambiguous: True if alias has contextual constraints
        """
        patterns: List[Tuple[str, str, str, bool]] = []
        seen: Set[Tuple[str, str]] = set()

        for brand in self._brands.values():
            amb_aliases = brand.get_ambiguous_map()

            # 1. Canonical Name (lowercase and unaccented)
            c_low = brand.canonical_name.lower()
            if (c_low, brand.brand_id) not in seen:
                is_amb = c_low in amb_aliases
                patterns.append((c_low, brand.brand_id, "canonical", is_amb))
                seen.add((c_low, brand.brand_id))

            # 2. Aliases
            for alias in brand.aliases:
                is_amb = alias in amb_aliases
                p_type = "alias_ambiguous" if is_amb else "alias"
                if (alias, brand.brand_id) not in seen:
                    patterns.append((alias, brand.brand_id, p_type, is_amb))
                    seen.add((alias, brand.brand_id))
                # Add unaccented variant if distinct
                unacc = remove_vietnamese_accents(alias)
                if unacc != alias and (unacc, brand.brand_id) not in seen:
                    patterns.append((unacc, brand.brand_id, f"{p_type}_unaccented", is_amb))
                    seen.add((unacc, brand.brand_id))

            # 3. Products
            for prod in brand.products:
                is_amb = prod in amb_aliases
                if (prod, brand.brand_id) not in seen:
                    patterns.append((prod, brand.brand_id, "product", is_amb))
                    seen.add((prod, brand.brand_id))
                unacc = remove_vietnamese_accents(prod)
                if unacc != prod and (unacc, brand.brand_id) not in seen:
                    patterns.append((unacc, brand.brand_id, "product_unaccented", is_amb))
                    seen.add((unacc, brand.brand_id))

            # 4. Ambiguous aliases explicitly listed
            for amb_alias in brand.ambiguous_aliases:
                if (amb_alias.alias, brand.brand_id) not in seen:
                    patterns.append((amb_alias.alias, brand.brand_id, "alias_ambiguous", True))
                    seen.add((amb_alias.alias, brand.brand_id))

        # Sort patterns by length descending so longer phrases match first
        patterns.sort(key=lambda x: len(x[0]), reverse=True)
        return patterns
