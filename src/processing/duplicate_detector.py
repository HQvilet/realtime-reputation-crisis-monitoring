"""MinHash / LSH near-duplicate detection and campaign clustering.

Detects copy-paste / bot-campaign posts across a micro-batch (and optionally
against recent ``raw_posts``) using word k-shingles, deterministic MinHash
signatures, LSH banding, and exact Jaccard verification.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

DEFAULT_SIMILARITY_THRESHOLD = 0.70
DEFAULT_NUM_PERM = 64
DEFAULT_BANDS = 16
DEFAULT_SHINGLE_SIZE = 3

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)

# Deterministic 64-bit universal hashing constants (modulus = 2^61 - 1 Mersenne prime)
_MERSENNE_PRIME = (1 << 61) - 1


def _build_hash_params(num_perm: int) -> Tuple[Tuple[int, int], ...]:
    params: List[Tuple[int, int]] = []
    for idx in range(num_perm):
        digest = hashlib.sha256(f"minhash-perm-{idx}".encode("ascii")).digest()
        a = int.from_bytes(digest[:8], "big") % (_MERSENNE_PRIME - 1) + 1
        b = int.from_bytes(digest[8:16], "big") % _MERSENNE_PRIME
        params.append((a, b))
    return tuple(params)


_HASH_PARAMS = _build_hash_params(DEFAULT_NUM_PERM)


def normalize_for_shingles(text: str) -> str:
    """Normalize text so minor formatting or URL differences do not hide clones."""
    cleaned = _URL_RE.sub(" ", text or "").lower()
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    return _SPACE_RE.sub(" ", cleaned).strip()


def build_shingles(text: str, *, k: int = DEFAULT_SHINGLE_SIZE) -> frozenset[int]:
    """Build hashed k-shingles from normalized text (word-level with char fallback)."""
    normalized = normalize_for_shingles(text)
    if not normalized:
        return frozenset()
    tokens = normalized.split(" ")
    if len(tokens) >= k:
        grams = (" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1))
    elif len(normalized) >= k:
        grams = (normalized[i : i + k] for i in range(len(normalized) - k + 1))
    else:
        grams = (normalized,)
    return frozenset(
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "big")
        % _MERSENNE_PRIME
        for g in grams
    )


def minhash_signature(
    shingles: Iterable[int], *, num_perm: int = DEFAULT_NUM_PERM
) -> Tuple[int, ...]:
    """Compute a deterministic MinHash signature over integer shingles."""
    shingle_set = tuple(shingles)
    if not shingle_set:
        return (_MERSENNE_PRIME,) * num_perm
    params = _HASH_PARAMS if num_perm == DEFAULT_NUM_PERM else _build_hash_params(num_perm)
    sig: List[int] = []
    for a, b in params:
        min_val = _MERSENNE_PRIME
        for s in shingle_set:
            hv = (a * s + b) % _MERSENNE_PRIME
            if hv < min_val:
                min_val = hv
        sig.append(min_val)
    return tuple(sig)


def jaccard_similarity(a: frozenset[int], b: frozenset[int]) -> float:
    """Exact Jaccard similarity between two shingle sets."""
    if not a or not b:
        return 0.0
    union_len = len(a | b)
    if union_len == 0:
        return 0.0
    return len(a & b) / union_len


def make_cluster_id(canonical_post_id: str) -> str:
    """Build a compact deterministic cluster identifier from the canonical post_id."""
    digest = hashlib.sha1(canonical_post_id.encode("utf-8")).hexdigest()[:12]
    return f"dup_{digest}"


@dataclass(frozen=True)
class DuplicateMatch:
    """Duplicate detection decision for one post."""

    post_id: str
    is_duplicate: bool
    cluster_id: Optional[str]
    similarity: float = 0.0
    canonical_post_id: Optional[str] = None


class MinHashDuplicateDetector:
    """Incremental MinHash + LSH detector for near-duplicate campaign posts."""

    def __init__(
        self,
        *,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        num_perm: int = DEFAULT_NUM_PERM,
        bands: int = DEFAULT_BANDS,
        shingle_size: int = DEFAULT_SHINGLE_SIZE,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        self.threshold = float(threshold)
        self.num_perm = int(num_perm)
        self.bands = int(bands)
        self.rows_per_band = self.num_perm // self.bands
        self.shingle_size = int(shingle_size)

        self._buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = {}
        self._shingles: Dict[str, frozenset[int]] = {}
        self._clusters: Dict[str, str] = {}  # post_id -> canonical_post_id
        self._cluster_sizes: Dict[str, int] = {}

    def seed_reference_posts(
        self, posts: Sequence[Tuple[str, str]]
    ) -> None:
        """Index historical ``(post_id, text)`` pairs before scoring a new batch."""
        for post_id, text in posts:
            pid = str(post_id)
            if pid in self._shingles:
                continue
            shingles = build_shingles(text, k=self.shingle_size)
            if not shingles:
                continue
            sig = minhash_signature(shingles, num_perm=self.num_perm)
            self._index_post(pid, shingles, sig, canonical_id=pid)

    def _index_post(
        self,
        post_id: str,
        shingles: frozenset[int],
        signature: Tuple[int, ...],
        *,
        canonical_id: str,
    ) -> None:
        self._shingles[post_id] = shingles
        self._clusters[post_id] = canonical_id
        self._cluster_sizes[canonical_id] = self._cluster_sizes.get(canonical_id, 0) + 1
        for band_idx in range(self.bands):
            start = band_idx * self.rows_per_band
            band_key = (band_idx, signature[start : start + self.rows_per_band])
            self._buckets.setdefault(band_key, []).append(post_id)

    def detect_one(self, post_id: str, text: str) -> DuplicateMatch:
        """Evaluate one post against already indexed posts and add it to the index."""
        pid = str(post_id)
        shingles = build_shingles(text, k=self.shingle_size)
        if not shingles:
            return DuplicateMatch(post_id=pid, is_duplicate=False, cluster_id=None)

        sig = minhash_signature(shingles, num_perm=self.num_perm)
        candidates: Set[str] = set()
        for band_idx in range(self.bands):
            start = band_idx * self.rows_per_band
            band_key = (band_idx, sig[start : start + self.rows_per_band])
            candidates.update(self._buckets.get(band_key, ()))

        best_id: Optional[str] = None
        best_sim = 0.0
        for cand_id in candidates:
            if cand_id == pid:
                continue
            sim = jaccard_similarity(shingles, self._shingles[cand_id])
            if sim >= self.threshold and sim > best_sim:
                best_sim = sim
                best_id = cand_id

        if best_id is not None:
            canonical_id = self._clusters.get(best_id, best_id)
            self._index_post(pid, shingles, sig, canonical_id=canonical_id)
            return DuplicateMatch(
                post_id=pid,
                is_duplicate=True,
                cluster_id=make_cluster_id(canonical_id),
                similarity=round(best_sim, 4),
                canonical_post_id=canonical_id,
            )

        self._index_post(pid, shingles, sig, canonical_id=pid)
        return DuplicateMatch(post_id=pid, is_duplicate=False, cluster_id=None)

    @staticmethod
    def _sort_timestamp(value: object) -> float:
        """Parse ISO-8601 timestamp to UTC epoch seconds for timezone-safe ordering."""
        if isinstance(value, datetime):
            dt = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
            return dt.timestamp()
        if isinstance(value, str) and value.strip():
            try:
                dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc).timestamp()
            except ValueError:
                pass
        return float("inf")

    def detect_batch(
        self, posts: Sequence[Mapping[str, object]]
    ) -> Dict[str, DuplicateMatch]:
        """Detect duplicates across a batch of posts (ordered oldest-first when possible)."""
        ordered = sorted(
            posts,
            key=lambda p: (
                self._sort_timestamp(p.get("created_at")),
                self._sort_timestamp(p.get("scraped_at")),
                str(p.get("post_id") or ""),
            ),
        )
        raw_matches: Dict[str, DuplicateMatch] = {}
        for post in ordered:
            pid = str(post.get("post_id") or "")
            text = str(post.get("clean_text") or post.get("text") or "")
            if not pid:
                continue
            raw_matches[pid] = self.detect_one(pid, text)

        # Assign the shared cluster_id to the canonical post too whenever a cluster has >=2 members.
        final: Dict[str, DuplicateMatch] = {}
        for pid, match in raw_matches.items():
            canonical_id = self._clusters.get(pid, pid)
            if self._cluster_sizes.get(canonical_id, 1) >= 2:
                final[pid] = DuplicateMatch(
                    post_id=pid,
                    is_duplicate=match.is_duplicate,
                    cluster_id=make_cluster_id(canonical_id),
                    similarity=match.similarity,
                    canonical_post_id=canonical_id if match.is_duplicate else None,
                )
            else:
                final[pid] = match
        return final
