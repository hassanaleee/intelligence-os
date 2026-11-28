import asyncio
import logging
import math
import os
import re
from typing import List, Optional
import httpx

from app.core.config import settings
from app.services.retrieval_service import SearchResultItem

logger = logging.getLogger(__name__)


STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "and", "or", "but", "for", "with", "this", "that", "these", "those",
    "is", "are", "was", "were", "been", "being", "have", "has", "had", "does",
    "did", "doing", "would", "should", "could", "from", "into", "during",
    "before", "after", "above", "below", "to", "of", "in", "on", "at", "by",
    "an", "a", "it", "its", "they", "them", "their", "tell", "me", "about",
}


def compute_deterministic_cross_score(
    query: str,
    content: str,
    heading: Optional[str] = None,
    title: Optional[str] = None,
) -> float:
    """
    Deterministic cross-attention similarity scoring matrix for offline/local reranking.
    Jointly evaluates salient query tokens (accounting for stop words), exact phrase matches,
    document title/entity propagation, and section headings against chunk content.
    """
    query_clean = query.lower().strip()
    content_clean = content.lower().strip()
    heading_clean = (heading or "").lower().strip()
    title_clean = (title or "").lower().strip()

    if not query_clean or not content_clean:
        return 0.0

    exact_phrase_bonus = 0.0
    if query_clean in content_clean:
        exact_phrase_bonus = 0.45
    elif len(query_clean.split()) > 2:
        q_words = query_clean.split()
        for i in range(len(q_words) - 1):
            subphrase = f"{q_words[i]} {q_words[i+1]}"
            if subphrase in content_clean:
                exact_phrase_bonus = max(exact_phrase_bonus, 0.25)

    all_tokens = [w for w in re.findall(r"\w+", query_clean) if len(w) > 1]
    content_tokens = [w for w in all_tokens if w not in STOPWORDS] or all_tokens
    if not content_tokens:
        return 0.0

    matched_content_tokens = 0.0
    tf_sum = 0

    for token in content_tokens:
        stem = token[:-1] if token.endswith("s") and len(token) > 3 else token
        in_content = token in content_clean or stem in content_clean
        in_title = token in title_clean or stem in title_clean
        in_heading = token in heading_clean or stem in heading_clean

        if in_content:
            matched_content_tokens += 1.0
            count = len(re.findall(r"\b" + re.escape(token) + r"\b", content_clean))
            tf_sum += min(max(count, 1), 5)
        elif in_title or in_heading:
            matched_content_tokens += 0.85

    token_coverage = matched_content_tokens / len(content_tokens)
    tf_score = min(0.25, tf_sum * 0.05)

    meta_bonus = 0.0
    for token in content_tokens:
        if token in heading_clean:
            meta_bonus += 0.1
        if token in title_clean:
            meta_bonus += 0.08
    meta_bonus = min(0.25, meta_bonus)

    role_bonus = 0.0
    for token in content_tokens:
        if (token in content_clean) and (token not in title_clean):
            role_bonus += 0.20
    role_bonus = min(0.30, role_bonus)

    raw_score = (
        (0.45 * token_coverage)
        + exact_phrase_bonus
        + tf_score
        + meta_bonus
        + role_bonus
    )

    calibrated_score = 1.0 / (1.0 + math.exp(-3.2 * (raw_score - 0.42)))
    return round(float(calibrated_score), 4)


def deduplicate_candidates(candidates: List[SearchResultItem]) -> List[SearchResultItem]:
    """
    Deduplicates candidates with identical or near-identical content so multiple
    document uploads or chunk overlaps do not crowd out distinct informative chunks.
    """
    seen_signatures = set()
    deduped = []
    for c in candidates:
        sig = re.sub(r"\s+", " ", c.content.strip().lower())[:160]
        if sig not in seen_signatures:
            seen_signatures.add(sig)
            deduped.append(c)
    return deduped


class RerankerService:
    """
    Pluggable Cross-Encoder Reranking Service.
    Supports:
    1. Cohere Rerank API (if COHERE_API_KEY is configured)
    2. sentence-transformers CrossEncoder (non-blocking via asyncio.to_thread)
    3. Deterministic cross-encoder matrix for offline/testing environments
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        cohere_api_key: Optional[str] = None,
        provider: Optional[str] = None,
    ):
        self.model_name = model_name or settings.RERANKER_MODEL
        self.cohere_api_key = (
            cohere_api_key if cohere_api_key is not None else settings.COHERE_API_KEY
        )
        self._explicit_provider = provider.lower() if provider else None
        self._cross_encoder = None
        self._cross_encoder_initialized = False

    @property
    def provider(self) -> str:
        if self._explicit_provider:
            return self._explicit_provider
        return os.environ.get("RERANKER_PROVIDER", settings.RERANKER_PROVIDER).lower()

    def _get_cross_encoder(self):
        """Attempts to load sentence-transformers CrossEncoder lazily if available."""
        if not self._cross_encoder_initialized:
            self._cross_encoder_initialized = True
            try:
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder(self.model_name)
                logger.info(f"Loaded sentence-transformers CrossEncoder: {self.model_name}")
            except Exception as exc:
                logger.debug(
                    f"CrossEncoder model not loaded ({exc}). Using Cohere or deterministic reranker."
                )
                self._cross_encoder = None
        return self._cross_encoder

    async def _rerank_cohere(
        self, query: str, candidates: List[SearchResultItem], top_k: int
    ) -> Optional[List[SearchResultItem]]:
        """Rerank candidates using Cohere Rerank API."""
        if not self.cohere_api_key or not self.cohere_api_key.strip():
            return None

        try:
            docs = [c.content for c in candidates]
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.post(
                    "https://api.cohere.com/v2/rerank",
                    headers={
                        "Authorization": f"Bearer {self.cohere_api_key.strip()}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "rerank-v3.5",
                        "query": query,
                        "documents": docs,
                        "top_n": top_k,
                    },
                )
                if res.status_code == 200:
                    data = res.json()
                    results = data.get("results", [])
                    reranked: List[SearchResultItem] = []
                    for r in results:
                        idx = r["index"]
                        relevance = float(r["relevance_score"])
                        candidate = candidates[idx]
                        candidate.rerank_score = round(relevance, 4)
                        reranked.append(candidate)
                    deduped = deduplicate_candidates(reranked)
                    return deduped[:top_k]
                logger.warning(f"Cohere Rerank API error {res.status_code}: {res.text}")
        except Exception as exc:
            logger.warning(f"Cohere reranking failed: {exc}")

        return None

    def _predict_cross_encoder_sync(self, pairs: List[List[str]]):
        encoder = self._get_cross_encoder()
        if encoder is None:
            return None
        return encoder.predict(pairs)

    async def _rerank_cross_encoder(
        self, query: str, candidates: List[SearchResultItem], top_k: int
    ) -> Optional[List[SearchResultItem]]:
        """Rerank candidates using loaded local CrossEncoder offloaded to a worker thread."""
        try:
            pairs = [[query, c.content] for c in candidates]
            scores = await asyncio.to_thread(self._predict_cross_encoder_sync, pairs)
            if scores is None:
                return None

            for candidate, score in zip(candidates, scores):
                candidate.rerank_score = round(float(score), 4)

            sorted_candidates = sorted(
                candidates,
                key=lambda x: x.rerank_score if x.rerank_score is not None else 0.0,
                reverse=True,
            )
            deduped = deduplicate_candidates(sorted_candidates)
            return deduped[:top_k]
        except Exception as exc:
            logger.warning(f"Local CrossEncoder inference failed: {exc}")

        return None

    def _rerank_deterministic(
        self, query: str, candidates: List[SearchResultItem], top_k: int
    ) -> List[SearchResultItem]:
        """Deterministic cross-scoring algorithm for test suite and offline environments."""
        for c in candidates:
            score = compute_deterministic_cross_score(
                query=query,
                content=c.content,
                heading=c.section_heading,
                title=c.document_title,
            )
            c.rerank_score = score

        sorted_candidates = sorted(
            candidates,
            key=lambda x: x.rerank_score if x.rerank_score is not None else 0.0,
            reverse=True,
        )
        deduped = deduplicate_candidates(sorted_candidates)
        return deduped[:top_k]

    async def rerank(
        self,
        query: str,
        candidates: List[SearchResultItem],
        top_k: Optional[int] = None,
        offline: bool = False,
    ) -> List[SearchResultItem]:
        """
        Reranks a list of candidate chunks against the query.
        Ensures moderate candidates are preserved and returns top 3-5 candidates.
        """
        if not candidates:
            return []

        limit = top_k if top_k is not None else settings.RERANK_TOP_K
        limit = max(min(3, len(candidates)), min(limit, len(candidates)))

        active_provider = self.provider
        if offline or active_provider == "deterministic":
            return self._rerank_deterministic(query, candidates, limit)

        if active_provider in ("auto", "cohere"):
            cohere_results = await self._rerank_cohere(query, candidates, limit)
            if cohere_results is not None:
                return cohere_results
            if active_provider == "cohere":
                return self._rerank_deterministic(query, candidates, limit)

        if active_provider in ("auto", "local"):
            local_results = await self._rerank_cross_encoder(query, candidates, limit)
            if local_results is not None:
                return local_results

        return self._rerank_deterministic(query, candidates, limit)


# Global singleton reranker service
reranker_service = RerankerService()
