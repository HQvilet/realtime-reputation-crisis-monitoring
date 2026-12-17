"""Lightweight HTTP LLM client for brand verification & metadata enrichment.

Uses Python standard library ``urllib.request`` (zero extra dependencies) and
supports both Google Gemini (default model ``gemini-3.5-flash-lite``) and
OpenAI-compatible ``/chat/completions`` endpoints.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OPENAI_API_BASE = "https://api.openai.com/v1"

SYSTEM_PROMPT = """\
You are a Brand Registry analyst for a Vietnamese & English realtime reputation and crisis monitoring system.
Given an organization/entity mention discovered by an NER model and sample social-media contexts where it appeared, determine:
1. Whether it is a real commercial brand, company, enterprise, bank, platform, or consumer product brand worth monitoring for reputation/crisis events.
   - Return is_brand=false for generic nouns, government agencies, ministries, courts, police, cities, countries, people's names, slang, hashtags without a brand, or noisy fragments.
2. If is_brand=true, produce a clean Brand Registry profile in strict JSON.

Output ONLY a single JSON object matching this schema:
{
  "is_brand": true | false,
  "confidence": 0.0 to 1.0,
  "reason": "short explanation in Vietnamese or English",
  "brand_id": "lowercase_ascii_snake_case",
  "canonical_name": "Official Brand Display Name",
  "aliases": ["lowercase alias 1", "khong dau alias", "common abbreviation"],
  "products": ["flagship product or service 1", "product 2"],
  "domains": ["example.com"],
  "ambiguous_aliases": [
    {"alias": "short_acronym", "contextual_cues": ["keyword1", "keyword2"], "min_cues_required": 1}
  ],
  "target_languages": ["vi", "en"],
  "description": "1-sentence description of the brand and industry"
}

Rules:
- Keep aliases lowercase. Put short acronyms (<= 3 chars) or common words into ambiguous_aliases with contextual_cues rather than aliases.
- Do not invent fake domains; leave domains empty if unsure.
- If is_brand=false, set brand_id="", canonical_name="", aliases=[], products=[], domains=[], ambiguous_aliases=[], description="".
"""


class LLMClientError(RuntimeError):
    """Raised when an LLM HTTP call or JSON response parsing fails."""


def parse_llm_json(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object returned by an LLM, tolerating markdown code fences."""
    if not raw_text or not raw_text.strip():
        raise LLMClientError("Empty response text from LLM")

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"Failed to parse LLM JSON: {exc}: {cleaned[:200]}") from exc

    if not isinstance(parsed, dict):
        raise LLMClientError(f"Expected JSON object from LLM, got {type(parsed).__name__}")
    return parsed


def _build_user_prompt(candidate_name: str, sample_contexts: List[str]) -> str:
    cleaned_contexts = [c.strip() for c in (sample_contexts or []) if c and c.strip()][:5]
    if cleaned_contexts:
        context_block = "\n".join(f"- {ctx}" for ctx in cleaned_contexts)
    else:
        context_block = "- (no sample context provided)"
    return (
        f"Candidate entity name: {candidate_name.strip()}\n"
        f"Sample social media contexts:\n{context_block}\n\n"
        "Respond with valid JSON only."
    )


def _normalize_llm_response(data: Dict[str, Any], *, model: str) -> Dict[str, Any]:
    is_brand = bool(data.get("is_brand", False))
    try:
        confidence = float(data.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    ambiguous_raw = data.get("ambiguous_aliases") or []
    ambiguous_clean: List[Dict[str, Any]] = []
    if isinstance(ambiguous_raw, list):
        for item in ambiguous_raw:
            if isinstance(item, dict) and str(item.get("alias") or "").strip():
                cues = item.get("contextual_cues") or []
                ambiguous_clean.append(
                    {
                        "alias": str(item["alias"]).strip().lower(),
                        "contextual_cues": [
                            str(c).strip().lower() for c in cues if str(c).strip()
                        ],
                        "min_cues_required": max(1, int(item.get("min_cues_required", 1) or 1)),
                    }
                )
            elif isinstance(item, str) and item.strip():
                ambiguous_clean.append(
                    {
                        "alias": item.strip().lower(),
                        "contextual_cues": [],
                        "min_cues_required": 1,
                    }
                )

    def _str_list(val: Any) -> List[str]:
        if not isinstance(val, list):
            return []
        return [str(x).strip() for x in val if str(x).strip()]

    target_langs = _str_list(data.get("target_languages")) or ["vi", "en"]

    return {
        "is_brand": is_brand,
        "confidence": confidence,
        "reason": str(data.get("reason") or "").strip(),
        "brand_id": str(data.get("brand_id") or "").strip().lower(),
        "canonical_name": str(data.get("canonical_name") or "").strip(),
        "aliases": _str_list(data.get("aliases")),
        "products": _str_list(data.get("products")),
        "domains": _str_list(data.get("domains")),
        "ambiguous_aliases": ambiguous_clean,
        "target_languages": target_langs,
        "description": str(data.get("description") or "").strip(),
        "llm_model": model,
    }


class LLMBrandEnricher:
    """Enriches discovered NER candidate names into structured Brand Registry entries."""

    def __init__(
        self,
        *,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        model: str = "gemini-3.5-flash-lite",
        api_url: Optional[str] = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.provider = (provider or "gemini").strip().lower()
        self.api_key = (api_key or "").strip() or None
        self.model = (model or "gemini-3.5-flash-lite").strip()
        self.api_url = (api_url or "").strip().rstrip("/") or None
        self.timeout_seconds = float(timeout_seconds)

    @classmethod
    def from_settings(cls, settings: Any) -> "LLMBrandEnricher":
        return cls(
            provider=getattr(settings, "enrichment_llm_provider", "gemini"),
            api_key=getattr(settings, "enrichment_llm_api_key", None),
            model=getattr(settings, "enrichment_llm_model", "gemini-3.5-flash-lite"),
            api_url=getattr(settings, "enrichment_llm_api_url", None),
        )

    def enrich_brand(
        self, candidate_name: str, sample_contexts: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Call configured LLM provider and return normalized brand enrichment dict."""
        if not self.api_key:
            raise LLMClientError(
                "ENRICHMENT_LLM_API_KEY is not configured. Set it in .env before running enrichment."
            )

        user_prompt = _build_user_prompt(candidate_name, sample_contexts or [])
        if self.provider == "gemini":
            raw_text = self._call_gemini(user_prompt)
        elif self.provider in {"openai", "openai_compatible"}:
            raw_text = self._call_openai_compatible(user_prompt)
        else:
            raise LLMClientError(f"Unsupported ENRICHMENT_LLM_PROVIDER: {self.provider!r}")

        parsed = parse_llm_json(raw_text)
        return _normalize_llm_response(parsed, model=self.model)

    def _http_post_json(
        self, url: str, payload: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise LLMClientError(
                f"LLM HTTP {exc.code} error from {self.provider}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(f"LLM network error ({self.provider}): {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"Invalid JSON envelope from {self.provider}: {exc}") from exc

    def _call_gemini(self, user_prompt: str) -> str:
        base = self.api_url or DEFAULT_GEMINI_API_BASE
        encoded_model = urllib.parse.quote(self.model, safe="")
        encoded_key = urllib.parse.quote(self.api_key or "", safe="")
        url = f"{base}/models/{encoded_model}:generateContent?key={encoded_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        envelope = self._http_post_json(url, payload, headers={})
        try:
            candidates = envelope.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            text_chunks = [str(p.get("text", "")) for p in parts if isinstance(p, dict)]
            return "\n".join(text_chunks).strip()
        except (IndexError, KeyError, TypeError) as exc:
            raise LLMClientError(
                f"Unexpected Gemini response structure: {str(envelope)[:300]}"
            ) from exc

    def _call_openai_compatible(self, user_prompt: str) -> str:
        base = self.api_url or DEFAULT_OPENAI_API_BASE
        url = f"{base}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        envelope = self._http_post_json(url, payload, headers=headers)
        try:
            choices = envelope.get("choices") or []
            content = choices[0]["message"]["content"]
            return str(content or "").strip()
        except (IndexError, KeyError, TypeError) as exc:
            raise LLMClientError(
                f"Unexpected OpenAI-compatible response structure: {str(envelope)[:300]}"
            ) from exc
