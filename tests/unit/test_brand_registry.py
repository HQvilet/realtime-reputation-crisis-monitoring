"""Unit tests for Brand Registry catalog."""

from src.processing.brand_registry import BrandRegistry

_SAMPLE_ROWS = [
    {
        "brand_id": "vinfast",
        "canonical_name": "VinFast",
        "aliases": ["vinfast", "vin fast", "vinfat", "vinphat", "hãng xe vinfast"],
        "products": ["vf3", "vf5", "vf8", "vf9", "fadil", "klara"],
        "domains": ["vinfastauto.com", "vinfast.vn"],
        "ambiguous_aliases": [
            {
                "alias": "vf",
                "contextual_cues": ["xe", "ô tô", "pin", "trạm sạc", "ev"],
                "min_cues_required": 1,
            }
        ],
        "target_languages": ["vi", "en"],
        "description": "VinFast EV manufacturer",
    },
    {
        "brand_id": "shopee",
        "canonical_name": "Shopee",
        "aliases": ["shopee", "shoppee", "sàn shopee"],
        "products": ["shopeepay", "shopeefood", "spaylater"],
        "domains": ["shopee.vn", "shopee.com"],
        "ambiguous_aliases": [],
        "target_languages": ["vi", "en"],
        "description": "Shopee e-commerce",
    },
]


def test_load_brand_registry_from_rows():
    registry = BrandRegistry.load_from_rows(_SAMPLE_ROWS)

    assert len(registry) == 2
    vf = registry.get("vinfast")
    assert vf is not None
    assert vf.canonical_name == "VinFast"
    assert "vf8" in vf.products
    assert "vinfastauto.com" in vf.domains
    assert any(a.alias == "vf" for a in vf.ambiguous_aliases)


def test_load_brand_registry_from_db(monkeypatch):
    from src.storage.repositories import BrandRegistryRepository

    monkeypatch.setattr(BrandRegistryRepository, "list_active_brands", lambda: _SAMPLE_ROWS)
    registry = BrandRegistry.load_from_db()
    assert len(registry) == 2
    assert registry.get("shopee") is not None


def test_registry_patterns():
    registry = BrandRegistry.load_from_rows(_SAMPLE_ROWS)

    patterns = registry.get_all_patterns()
    assert len(patterns) > 10

    # Ensure longer patterns come first
    lens = [len(p[0]) for p in patterns]
    assert lens == sorted(lens, reverse=True)

    # Check ambiguous flag on 'vf'
    vf_patterns = [p for p in patterns if p[0] == "vf"]
    assert len(vf_patterns) > 0
    assert any(p[3] is True for p in vf_patterns)  # is_ambiguous should be True
