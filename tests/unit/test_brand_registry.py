"""Unit tests for Brand Registry catalog."""

from pathlib import Path
import pytest
from src.processing.brand_registry import BrandRegistry, BrandEntity, AmbiguousAlias


def test_load_brand_registry():
    config_path = Path("configs/brand_registry.json")
    registry = BrandRegistry.load_from_json(config_path)

    assert len(registry) >= 14
    vf = registry.get("vinfast")
    assert vf is not None
    assert vf.canonical_name == "VinFast"
    assert "vf8" in vf.products
    assert "vinfastauto.com" in vf.domains
    assert any(a.alias == "vf" for a in vf.ambiguous_aliases)


def test_registry_patterns():
    config_path = Path("configs/brand_registry.json")
    registry = BrandRegistry.load_from_json(config_path)

    patterns = registry.get_all_patterns()
    assert len(patterns) > 50

    # Ensure longer patterns come first
    lens = [len(p[0]) for p in patterns]
    assert lens == sorted(lens, reverse=True)

    # Check ambiguous flag on 'vf'
    vf_patterns = [p for p in patterns if p[0] == "vf"]
    assert len(vf_patterns) > 0
    assert any(p[3] is True for p in vf_patterns)  # is_ambiguous should be True
