"""Unit tests for Multilingual Text Normalizer."""

import pytest
from src.processing.text_normalizer import (
    TextNormalizer,
    remove_vietnamese_accents,
    split_hashtag,
)


def test_unicode_nfc_and_whitespace():
    normalizer = TextNormalizer()
    text = "Thủ  đoạn   lừa   đảo \r\n trên   Shopee \t! "
    disp, lower = normalizer.normalize(text)
    assert disp == "Thủ đoạn lừa đảo trên Shopee !"
    assert "shopee" in lower


def test_hashtag_splitting():
    tag = "ShopeeLuaDao"
    split = split_hashtag(tag)
    assert split == "Shopee Lua Dao"

    tag2 = "VinFast_EV"
    assert split_hashtag(tag2) == "Vin Fast EV"

    normalizer = TextNormalizer()
    disp, lower = normalizer.normalize("Bài viết cảnh báo #ShopeeLuaDao và #GrabCar")
    assert "Shopee Lua Dao" in disp
    assert "Grab Car" in disp


def test_url_and_email_cleaning():
    normalizer = TextNormalizer()
    text = "Truy cập https://shopee.vn/order hoặc gửi mail test@example.com để khiếu nại"
    disp, lower = normalizer.normalize(text)
    assert "https://" not in disp
    assert "test@example.com" not in disp
    assert "khiếu nại" in disp


def test_teencode_expansion():
    normalizer = TextNormalizer(expand_teencode=True)
    text = "Shop này làm ăn ko uy tín, ko dc hoàn tiền vs đổi trả"
    disp, lower = normalizer.normalize(text)
    assert "không uy tín" in lower
    assert "được hoàn tiền" in lower
    assert "với đổi trả" in lower


def test_accent_removal():
    assert remove_vietnamese_accents("VinFast xe điện") == "VinFast xe dien"
    assert remove_vietnamese_accents("Lừa đảo chiếm đoạt tài sản") == "Lua dao chiem doat tai san"
