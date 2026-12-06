import asyncio
import hashlib
import logging
import math
import os
import re
import time
from typing import List, Optional
from openai import AsyncOpenAI

from app.core.config import settings
from app.core.metrics import EMBEDDING_DURATION_SECONDS
from app.services.cache_service import cache_service

logger = logging.getLogger(__name__)

# Feature-hashed vectors collide less at higher dimensions. The offline RAG benchmark
# thresholds were calibrated with 1536-dim hashed vectors, so offline evaluation keeps
# that size wherever the vector column has no fixed width (SQLite stores JSON lists).
# pgvector columns are fixed at EMBEDDING_DIM, so Postgres must use that instead.
OFFLINE_BENCHMARK_EMBEDDING_DIM = 1536


def resolve_offline_embedding_dim(dialect_name: str) -> int:
    """Dimension for deterministic offline-evaluation embeddings on the given SQL dialect."""
    if dialect_name == "postgresql":
        return settings.EMBEDDING_DIM
    return OFFLINE_BENCHMARK_EMBEDDING_DIM


def generate_deterministic_mock_embedding(text: str, dim: int = 384) -> List[float]:
    """
    Generates a deterministic vector using feature hashing.
    Used ONLY when EMBEDDING_PROVIDER is explicitly set to 'mock' or in unit testing.
    """
    cleaned = text.lower().strip()
    if not cleaned:
        vec = [0.0] * dim
        vec[0] = 1.0
        return vec

    tokens = re.findall(r"\w+", cleaned)
    shingles = [cleaned[i : i + 4] for i in range(max(0, len(cleaned) - 3))]
    features = tokens + shingles[:60]

    vector = [0.0] * dim

    for feature in features:
        h = hashlib.sha256(feature.encode("utf-8")).digest()
        idx1 = int.from_bytes(h[0:2], "big") % dim
        idx2 = int.from_bytes(h[2:4], "big") % dim
        idx3 = int.from_bytes(h[4:6], "big") % dim
        sign1 = 1.0 if h[6] % 2 == 0 else -1.0
        sign2 = 1.0 if h[7] % 2 == 0 else -1.0
        sign3 = 1.0 if h[8] % 2 == 0 else -1.0

        vector[idx1] += sign1
        vector[idx2] += sign2
        vector[idx3] += sign3

    norm = math.sqrt(sum(v * v for v in vector))
    if norm > 0:
        return [round(v / norm, 6) for v in vector]
    vector[0] = 1.0
    return vector


class EmbeddingService:
    """
    Asynchronous vector embedding service with batching and Redis caching.
    Supports:
    - 'local' / 'sentence-transformers': Local sentence-transformers/all-MiniLM-L6-v2 (384-dim)
    - 'openai': OpenAI text-embedding-3-small
    - 'mock': Deterministic feature-hashed vector for testing
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dim: Optional[int] = None,
        provider: Optional[str] = None,
    ):
        self.api_key = api_key
        self.model = model or settings.EMBEDDING_MODEL
        self.dim = dim or settings.EMBEDDING_DIM
        self._explicit_provider = provider.lower() if provider else None
        self._client: Optional[AsyncOpenAI] = None
        self._cached_key: Optional[str] = None
        self._local_model = None

    @property
    def provider(self) -> str:
        if self._explicit_provider:
            return self._explicit_provider
        return os.environ.get("EMBEDDING_PROVIDER", settings.EMBEDDING_PROVIDER).lower()

    @provider.setter
    def provider(self, value: str) -> None:
        self._explicit_provider = value.lower() if value else None

    @property
    def client(self) -> Optional[AsyncOpenAI]:
        current_key = self.api_key or settings.OPENAI_API_KEY
        if current_key and current_key.strip():
            if self._client is None or self._cached_key != current_key:
                try:
                    self._client = AsyncOpenAI(api_key=current_key.strip())
                    self._cached_key = current_key
                except Exception as exc:
                    logger.warning(f"Failed to initialize OpenAI client: {exc}.")
                    self._client = None
        else:
            self._client = None
        return self._client

    def _get_local_model(self):
        """Lazy loader for local SentenceTransformer model."""
        if self._local_model is None:
            logger.info(f"Loading local SentenceTransformer model: {self.model}")
            from sentence_transformers import SentenceTransformer

            self._local_model = SentenceTransformer(self.model)
        return self._local_model

    async def generate_embedding(self, text: str) -> List[float]:
        """Generate a single vector embedding."""
        embeddings = await self.generate_embeddings_batch([text])
        return embeddings[0]

    async def _compute_uncached_batch(
        self, active_provider: str, texts: List[str]
    ) -> List[List[float]]:
        batch_size = max(1, settings.EMBEDDING_BATCH_SIZE)

        if active_provider in ("local", "sentence-transformers"):
            try:
                local_model = self._get_local_model()
                safe_texts = [t if t.strip() else " " for t in texts]
                all_vectors: List[List[float]] = []
                for start in range(0, len(safe_texts), batch_size):
                    sub_batch = safe_texts[start : start + batch_size]
                    raw_embeddings = await asyncio.to_thread(
                        local_model.encode,
                        sub_batch,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                    )
                    all_vectors.extend(e.tolist() for e in raw_embeddings)
                return all_vectors
            except Exception as exc:
                logger.error(f"Local sentence-transformers embedding failed: {exc}")
                raise RuntimeError(
                    f"Local embedding generation failed with model '{self.model}': {exc}"
                ) from exc

        if active_provider == "openai":
            openai_client = self.client
            if not openai_client:
                raise ValueError("EMBEDDING_PROVIDER is 'openai' but OPENAI_API_KEY is not set.")
            try:
                safe_texts = [t if t.strip() else " " for t in texts]
                all_vectors = []
                for start in range(0, len(safe_texts), batch_size):
                    sub_batch = safe_texts[start : start + batch_size]
                    response = await openai_client.embeddings.create(
                        input=sub_batch,
                        model=self.model,
                    )
                    all_vectors.extend(item.embedding for item in response.data)
                return all_vectors
            except Exception as exc:
                logger.error(f"OpenAI embedding API call failed: {exc}")
                raise RuntimeError(f"OpenAI embedding generation failed: {exc}") from exc

        if active_provider == "mock":
            return [generate_deterministic_mock_embedding(t, dim=self.dim) for t in texts]

        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER: '{active_provider}'. Supported: 'local', 'openai', 'mock'"
        )

    async def generate_embeddings_batch(
        self, texts: List[str], use_cache: bool = True
    ) -> List[List[float]]:
        """
        Generate embeddings for a batch of text strings using configured provider,
        leveraging Redis embedding cache for non-mock providers.
        """
        if not texts:
            return []

        active_provider = self.provider
        t0 = time.perf_counter()

        # Skip Redis roundtrip for ultra-fast deterministic mock vectors
        if active_provider == "mock":
            vecs = await self._compute_uncached_batch(active_provider, texts)
            EMBEDDING_DURATION_SECONDS.labels(provider=active_provider, cached="false").observe(
                time.perf_counter() - t0
            )
            return vecs

        cached_map = (
            await cache_service.get_embeddings_batch(active_provider, self.model, texts)
            if use_cache
            else {}
        )
        missing_indices = [i for i in range(len(texts)) if i not in cached_map]

        if not missing_indices:
            EMBEDDING_DURATION_SECONDS.labels(provider=active_provider, cached="true").observe(
                time.perf_counter() - t0
            )
            return [cached_map[i] for i in range(len(texts))]

        missing_texts = [texts[i] for i in missing_indices]
        computed = await self._compute_uncached_batch(active_provider, missing_texts)

        for idx, vec in zip(missing_indices, computed):
            cached_map[idx] = vec

        if use_cache:
            await cache_service.set_embeddings_batch(
                active_provider, self.model, missing_texts, computed
            )

        EMBEDDING_DURATION_SECONDS.labels(provider=active_provider, cached="false").observe(
            time.perf_counter() - t0
        )
        return [cached_map[i] for i in range(len(texts))]


# Global singleton instance
embedding_service = EmbeddingService()
