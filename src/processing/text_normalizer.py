"""Multilingual text normalization module for reputation & crisis monitoring."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Tuple

# Common Vietnamese teencode and abbreviation dictionary
VIETNAMESE_TEENCODE_MAP: Dict[str, str] = {
    "ko": "không",
    "k": "không",
    "khong": "không",
    "hong": "không",
    "hông": "không",
    "kô": "không",
    "hok": "không",
    "dc": "được",
    "đc": "được",
    "duoc": "được",
    "vs": "với",
    "wa": "quá",
    "h": "giờ",
    "ng": "người",
    "ngta": "người ta",
    "b": "bạn",
    "e": "em",
    "a": "anh",
    "mn": "mọi người",
    "j": "gì",
    "cx": "cũng",
    "bik": "biết",
    "bt": "biết",
    "tg": "thời gian",
    "nv": "nhân viên",
    "sp": "sản phẩm",
    "ad": "admin",
    "app": "ứng dụng",
    "fb": "facebook",
    "acc": "tài khoản",
}

# Regex patterns
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
RE_HASHTAG = re.compile(r"#([A-Za-z0-9_À-ỹ]+)")
RE_MULTISPACE = re.compile(r"\s+")
RE_REPEATED_PUNCT = re.compile(r"([!?.,])\1+")
RE_REPEATED_CHARS = re.compile(r"(.)\1{2,}")  # e.g. "lừa đảoooooo" -> "lừa đảoo"

# Vietnamese character map for accent removal
VIETNAMESE_ACCENTS = {
    "a": "aàáảãạăằắẳẵặâầấẩẫậ",
    "A": "AÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬ",
    "d": "dđ",
    "D": "DĐ",
    "e": "eèéẻẽẹêềếểễệ",
    "E": "EÈÉẺẼẸÊỀẾỂỄỆ",
    "i": "iìíỉĩị",
    "I": "IÌÍỈĨỊ",
    "o": "oòóỏõọôồốổỗộơờớởỡợ",
    "O": "OÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢ",
    "u": "uùúủũụưừứửữự",
    "U": "UÙÚỦŨỤƯỪỨỬỮỰ",
    "y": "yỳýỷỹỵ",
    "Y": "YỲÝỶỸỴ",
}
ACCENT_LOOKUP = {char: base for base, chars in VIETNAMESE_ACCENTS.items() for char in chars}


def remove_vietnamese_accents(text: str) -> str:
    """Strip Vietnamese diacritics while keeping alphanumeric characters intact."""
    return "".join(ACCENT_LOOKUP.get(c, c) for c in text)


def split_hashtag(tag: str) -> str:
    """Split CamelCase hashtag into distinct words (e.g. #ShopeeLuaDao -> Shopee Lua Dao)."""
    tag = tag.replace("_", " ")
    s1 = re.sub(r"([a-z0-9à-ỹ])([A-ZÀ-Ỹ])", r"\1 \2", tag)
    return RE_MULTISPACE.sub(" ", s1).strip()


class TextNormalizer:
    """Normalizes text for downstream NLP processing and entity linking."""

    def __init__(self, expand_teencode: bool = True):
        self.expand_teencode = expand_teencode

    def normalize(self, text: str) -> Tuple[str, str]:
        """Normalize input text.

        Returns:
            Tuple[str, str]: (display_clean_text, normalized_lower_text)
                - display_clean_text: retains case, useful for display & NER
                - normalized_lower_text: lowercased and teencode-expanded for exact/fuzzy matching
        """
        if not text:
            return "", ""

        # 1. Unicode NFC normalization
        normalized = unicodedata.normalize("NFC", text)

        # 2. Normalize whitespace and newlines
        normalized = normalized.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")

        # 3. Clean URLs but keep domain references if needed
        normalized = RE_URL.sub(" ", normalized)
        normalized = RE_EMAIL.sub(" ", normalized)

        # 4. Expand hashtags (#VinFastLừaĐảo -> VinFast Lừa Đảo)
        def replace_hashtag(match: re.Match) -> str:
            raw_tag = match.group(1)
            return " " + split_hashtag(raw_tag) + " "

        normalized = RE_HASHTAG.sub(replace_hashtag, normalized)

        # 5. Collapse repeated characters (e.g. 'quáaaaa' -> 'quáa')
        normalized = RE_REPEATED_CHARS.sub(r"\1\1", normalized)

        # 6. Collapse repeated punctuations (e.g. '?????' -> '?')
        normalized = RE_REPEATED_PUNCT.sub(r"\1", normalized)

        # 7. Collapse spaces
        display_text = RE_MULTISPACE.sub(" ", normalized).strip()

        # Build lowercased version
        lower_tokens = display_text.lower().split()
        if self.expand_teencode:
            lower_tokens = [VIETNAMESE_TEENCODE_MAP.get(tok, tok) for tok in lower_tokens]
        lower_text = " ".join(lower_tokens)

        return display_text, lower_text
