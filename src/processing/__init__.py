"""Processing module exports."""

from src.processing.aspect_extractor import AspectExtractor, AspectMention
from src.processing.brand_registry import AmbiguousAlias, BrandEntity, BrandRegistry
from src.processing.candidate_generator import CandidateGenerator, CandidateMention
from src.processing.crisis_classifier import (
    ClassificationResult,
    CrisisClassifier,
    ModelNotAvailableError,
    get_classifier,
)
from src.processing.entity_linker import EntityLinkingResult, MultilingualEntityLinker
from src.processing.text_normalizer import TextNormalizer, remove_vietnamese_accents
from src.processing.topic_extractor import TopicExtractor, TopicItem

__all__ = [
    "AmbiguousAlias",
    "AspectExtractor",
    "AspectMention",
    "BrandEntity",
    "BrandRegistry",
    "CandidateGenerator",
    "CandidateMention",
    "ClassificationResult",
    "CrisisClassifier",
    "EntityLinkingResult",
    "ModelNotAvailableError",
    "MultilingualEntityLinker",
    "TextNormalizer",
    "TopicExtractor",
    "TopicItem",
    "get_classifier",
    "remove_vietnamese_accents",
]
