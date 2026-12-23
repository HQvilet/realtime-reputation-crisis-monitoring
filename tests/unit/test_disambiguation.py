"""Unit tests for Entity Disambiguation."""

from pathlib import Path
import pytest
from src.models.entity_disambiguation import (
    EntityDisambiguator,
    LinkingStatus,
)
from src.processing.brand_registry import BrandRegistry
from src.processing.candidate_generator import CandidateGenerator


@pytest.fixture
def disambiguator():
    registry = BrandRegistry.load_from_rows(
        [
            {
                "brand_id": "vinfast",
                "canonical_name": "VinFast",
                "aliases": ["vinfast", "vin fast"],
                "products": ["vf8"],
                "domains": ["vinfastauto.com"],
                "ambiguous_aliases": [
                    {
                        "alias": "vf",
                        "contextual_cues": ["xe", "ô tô", "pin", "trạm sạc", "ev"],
                        "min_cues_required": 1,
                    }
                ],
            },
            {
                "brand_id": "grab",
                "canonical_name": "Grab",
                "aliases": ["grab"],
                "products": ["grabfood", "grabcar"],
                "domains": ["grab.com"],
                "ambiguous_aliases": [],
            },
        ]
    )
    cand_gen = CandidateGenerator(registry)
    disam = EntityDisambiguator(registry)
    return cand_gen, disam


def test_ambiguous_alias_without_cues_discarded(disambiguator):
    cand_gen, disam = disambiguator
    # "vf" without auto/EV context cues
    text = "Hôm nay tôi xem chương trình trên kênh truyền hình vf rất hay"
    cands = cand_gen.generate_candidates(text, text.lower())
    results = disam.disambiguate(cands, text.lower())

    vf_results = [r for r in results if r.brand_id == "vinfast"]
    assert len(vf_results) > 0
    # Should be discarded due to lack of automotive/EV cues
    assert vf_results[0].status == LinkingStatus.DISCARDED
    assert vf_results[0].link_confidence < 0.50


def test_ambiguous_alias_with_cues_autolinked(disambiguator):
    cand_gen, disam = disambiguator
    # "vf" WITH automotive / battery cues
    text = "Chiếc xe điện vf của tôi vừa bị lỗi pin tại trạm sạc"
    cands = cand_gen.generate_candidates(text, text.lower())
    results = disam.disambiguate(cands, text.lower())

    vf_results = [r for r in results if r.brand_id == "vinfast"]
    assert len(vf_results) > 0
    assert vf_results[0].status == LinkingStatus.AUTO_LINKED
    assert vf_results[0].link_confidence >= 0.80
    assert len(vf_results[0].contextual_cues_found) >= 1


def test_canonical_brand_high_confidence(disambiguator):
    cand_gen, disam = disambiguator
    text = "Người dùng phản ánh dịch vụ GrabFood giao hàng trễ"
    cands = cand_gen.generate_candidates(text, text.lower())
    results = disam.disambiguate(cands, text.lower())

    grab_results = [r for r in results if r.brand_id == "grab"]
    assert len(grab_results) > 0
    assert grab_results[0].status == LinkingStatus.AUTO_LINKED
    assert grab_results[0].link_confidence >= 0.90


def test_semantic_mode_confirms_ambiguous_alias_via_brand_description():
    """TF-IDF semantic mode resolves ambiguous alias using brand.description even without exact cue match."""
    registry = BrandRegistry.load_from_rows(
        [
            {
                "brand_id": "vinfast",
                "canonical_name": "VinFast",
                "aliases": ["vinfast"],
                "products": ["vf8", "klara"],
                "ambiguous_aliases": [
                    {
                        "alias": "vf",
                        "contextual_cues": ["trạm sạc"],
                        "min_cues_required": 1,
                    }
                ],
                "description": "VinFast là nhà sản xuất phương tiện di chuyển chạy điện thông minh của tập đoàn Vingroup Việt Nam",
            },
            {
                "brand_id": "shopee",
                "canonical_name": "Shopee",
                "aliases": ["shopee"],
                "products": ["shopeepay"],
                "ambiguous_aliases": [],
                "description": "Shopee là sàn thương mại điện tử mua sắm trực tuyến và giao đồ ăn",
            },
        ]
    )
    cand_gen = CandidateGenerator(registry, use_ner=False)
    sem_disam = EntityDisambiguator(registry, mode="semantic", semantic_threshold=0.10)
    heur_disam = EntityDisambiguator(registry, mode="heuristic")

    # Mentions Vingroup & phương tiện chạy điện (in description), NOT the explicit cue "trạm sạc"
    text = "Mẫu vf mới của tập đoàn Vingroup là phương tiện chạy điện thông minh"
    cands = cand_gen.generate_candidates(text, text.lower())

    sem_res = [r for r in sem_disam.disambiguate(cands, text.lower()) if r.brand_id == "vinfast"]
    heur_res = [r for r in heur_disam.disambiguate(cands, text.lower()) if r.brand_id == "vinfast"]

    assert sem_res[0].status == LinkingStatus.AUTO_LINKED
    assert sem_res[0].semantic_score >= 0.10
    assert heur_res[0].status == LinkingStatus.DISCARDED


def test_ml_disambiguator_trains_and_scores_probabilities(tmp_path):
    import numpy as np

    X = np.array([
        [0.95, 0.0, 1.0, 0.4, 0.45, 0.2, 0.0],
        [0.90, 0.0, 1.0, 0.2, 0.35, 0.0, 0.0],
        [0.45, 1.0, 1.0, 0.6, 0.50, 0.2, 0.0],
        [0.45, 1.0, 0.0, 0.0, 0.01, 0.0, 0.0],
        [0.45, 1.0, 0.0, 0.0, 0.00, 0.0, 0.0],
        [0.45, 1.0, 0.0, 0.0, 0.02, 0.0, 0.0],
    ])
    y = np.array([1, 1, 1, 0, 0, 0])
    model_path = tmp_path / "entity_disambiguator_lr.joblib"
    EntityDisambiguator.train_ml_disambiguator(X, y, save_path=model_path)

    registry = BrandRegistry.load_from_rows([
        {
            "brand_id": "vinfast",
            "canonical_name": "VinFast",
            "aliases": ["vinfast"],
            "products": ["vf8"],
            "ambiguous_aliases": [{"alias": "vf", "contextual_cues": ["xe", "pin"], "min_cues_required": 1}],
            "description": "VinFast nhà sản xuất xe điện thông minh",
        }
    ])
    cand_gen = CandidateGenerator(registry, use_ner=False)
    ml_disam = EntityDisambiguator(registry, mode="ml", ml_model_path=model_path)

    good_text = "Xe điện VinFast VF8 đang được nhiều người quan tâm"
    bad_text = "Kênh truyền hình vf phát sóng lúc 8 giờ tối"

    good_res = ml_disam.disambiguate(cand_gen.generate_candidates(good_text, good_text.lower()), good_text.lower())
    bad_res = ml_disam.disambiguate(cand_gen.generate_candidates(bad_text, bad_text.lower()), bad_text.lower())

    assert good_res[0].status == LinkingStatus.AUTO_LINKED
    assert bad_res[0].status == LinkingStatus.DISCARDED
    assert good_res[0].link_confidence > bad_res[0].link_confidence

