"""
Tenant-isolated Redis caching service for Intelligence OS.
Handles retrieval query caching (with O(1) epoch invalidation per org),
embedding vector caching, org/user metadata caching, and distributed locks.
"""
import hashlib
import json
import logging
from typing import Any, Dict, List, Optional
import uuid

from app.core.config import settings
from app.core.metrics import CACHE_OPERATIONS_TOTAL
from app.core.redis import get_redis_client

logger = logging.getLogger(__name__)

_KEY_PREFIX = "ios:v1"


def _hash_payload(data: Any) -> str:
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class CacheService:
    """Provides strictly tenant-scoped Redis caching and distributed locks."""

    def __init__(self, enabled: Optional[bool] = None):
        self._enabled_override = enabled

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return settings.CACHE_ENABLED

    async def _client(self):
        return await get_redis_client(allow_mock=True)

    # ------------------------------------------------------------------
    # Tenant Document Epoch (O(1) retrieval cache invalidation per org)
    # ------------------------------------------------------------------
    def _epoch_key(self, org_id: uuid.UUID) -> str:
        return f"{_KEY_PREFIX}:org:{org_id}:doc_epoch"

    async def get_org_doc_epoch(self, org_id: uuid.UUID) -> int:
        if not self.enabled:
            return 0
        try:
            client = await self._client()
            val = await client.get(self._epoch_key(org_id))
            return int(val) if val is not None else 0
        except Exception as exc:
            logger.debug(f"Cache get_org_doc_epoch failed: {exc}")
            return 0

    async def bump_org_doc_epoch(self, org_id: uuid.UUID) -> int:
        """Invalidates all cached retrieval results for an organization in O(1)."""
        try:
            client = await self._client()
            new_epoch = await client.incr(self._epoch_key(org_id))
            return int(new_epoch)
        except Exception as exc:
            logger.debug(f"Cache bump_org_doc_epoch failed: {exc}")
            return 0

    # ------------------------------------------------------------------
    # Retrieval Query Cache (Strictly isolated by org_id + doc_epoch)
    # ------------------------------------------------------------------
    def _retrieval_key(
        self,
        org_id: uuid.UUID,
        epoch: int,
        query: str,
        top_k: int,
        vector_weight: float,
        filters: Optional[Dict[str, Any]] = None,
    ) -> str:
        digest = _hash_payload(
            {
                "q": query.strip().lower(),
                "top_k": top_k,
                "vw": round(vector_weight, 4),
                "filters": filters or {},
            }
        )
        return f"{_KEY_PREFIX}:org:{org_id}:epoch:{epoch}:retrieval:{digest}"

    async def get_retrieval_results(
        self,
        org_id: uuid.UUID,
        query: str,
        top_k: int,
        vector_weight: float,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        if not self.enabled:
            return None
        try:
            epoch = await self.get_org_doc_epoch(org_id)
            key = self._retrieval_key(org_id, epoch, query, top_k, vector_weight, filters)
            client = await self._client()
            raw = await client.get(key)
            if raw is not None:
                CACHE_OPERATIONS_TOTAL.labels(namespace="retrieval", outcome="hit").inc()
                return json.loads(raw)
            CACHE_OPERATIONS_TOTAL.labels(namespace="retrieval", outcome="miss").inc()
            return None
        except Exception as exc:
            logger.debug(f"Cache get_retrieval_results failed: {exc}")
            return None

    async def set_retrieval_results(
        self,
        org_id: uuid.UUID,
        query: str,
        top_k: int,
        vector_weight: float,
        items: List[Dict[str, Any]],
        filters: Optional[Dict[str, Any]] = None,
        ttl: Optional[int] = None,
    ) -> None:
        if not self.enabled:
            return
        try:
            epoch = await self.get_org_doc_epoch(org_id)
            key = self._retrieval_key(org_id, epoch, query, top_k, vector_weight, filters)
            client = await self._client()
            await client.set(
                key,
                json.dumps(items, default=str),
                ex=ttl or settings.CACHE_TTL_RETRIEVAL_SECONDS,
            )
        except Exception as exc:
            logger.debug(f"Cache set_retrieval_results failed: {exc}")

    # ------------------------------------------------------------------
    # Embedding Vector Cache
    # ------------------------------------------------------------------
    def _embedding_key(self, provider: str, model: str, text: str) -> str:
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{_KEY_PREFIX}:embed:{provider}:{model}:{text_hash}"

    async def get_embeddings_batch(
        self, provider: str, model: str, texts: List[str]
    ) -> Dict[int, List[float]]:
        """Returns mapping of text index -> cached embedding vector."""
        hits: Dict[int, List[float]] = {}
        if not self.enabled or not texts:
            return hits
        try:
            client = await self._client()
            keys = [self._embedding_key(provider, model, t) for t in texts]
            values = await client.mget(keys)
            for idx, raw in enumerate(values):
                if raw is not None:
                    hits[idx] = json.loads(raw)
                    CACHE_OPERATIONS_TOTAL.labels(namespace="embedding", outcome="hit").inc()
                else:
                    CACHE_OPERATIONS_TOTAL.labels(namespace="embedding", outcome="miss").inc()
        except Exception as exc:
            logger.debug(f"Cache get_embeddings_batch failed: {exc}")
        return hits

    async def set_embeddings_batch(
        self,
        provider: str,
        model: str,
        texts: List[str],
        embeddings: List[List[float]],
        ttl: Optional[int] = None,
    ) -> None:
        if not self.enabled or not texts:
            return
        try:
            client = await self._client()
            exp = ttl or settings.CACHE_TTL_EMBEDDING_SECONDS
            for text, vec in zip(texts, embeddings):
                key = self._embedding_key(provider, model, text)
                await client.set(key, json.dumps(vec), ex=exp)
        except Exception as exc:
            logger.debug(f"Cache set_embeddings_batch failed: {exc}")

    # ------------------------------------------------------------------
    # Organization & User Metadata Cache
    # ------------------------------------------------------------------
    def _org_meta_key(self, org_id: uuid.UUID) -> str:
        return f"{_KEY_PREFIX}:org:{org_id}:meta"

    def _user_profile_key(self, user_id: uuid.UUID, org_id: uuid.UUID) -> str:
        return f"{_KEY_PREFIX}:org:{org_id}:user:{user_id}:profile"

    async def get_org_metadata(self, org_id: uuid.UUID) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        try:
            client = await self._client()
            raw = await client.get(self._org_meta_key(org_id))
            if raw is not None:
                CACHE_OPERATIONS_TOTAL.labels(namespace="org_meta", outcome="hit").inc()
                return json.loads(raw)
            CACHE_OPERATIONS_TOTAL.labels(namespace="org_meta", outcome="miss").inc()
            return None
        except Exception:
            return None

    async def set_org_metadata(
        self, org_id: uuid.UUID, data: Dict[str, Any], ttl: Optional[int] = None
    ) -> None:
        if not self.enabled:
            return
        try:
            client = await self._client()
            await client.set(
                self._org_meta_key(org_id),
                json.dumps(data, default=str),
                ex=ttl or settings.CACHE_TTL_METADATA_SECONDS,
            )
        except Exception:
            pass

    async def invalidate_org_metadata(self, org_id: uuid.UUID) -> None:
        try:
            client = await self._client()
            await client.delete(self._org_meta_key(org_id))
        except Exception:
            pass

    async def get_user_profile(
        self, user_id: uuid.UUID, org_id: uuid.UUID
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        try:
            client = await self._client()
            raw = await client.get(self._user_profile_key(user_id, org_id))
            if raw is not None:
                CACHE_OPERATIONS_TOTAL.labels(namespace="user_profile", outcome="hit").inc()
                return json.loads(raw)
            CACHE_OPERATIONS_TOTAL.labels(namespace="user_profile", outcome="miss").inc()
            return None
        except Exception:
            return None

    async def set_user_profile(
        self,
        user_id: uuid.UUID,
        org_id: uuid.UUID,
        data: Dict[str, Any],
        ttl: Optional[int] = None,
    ) -> None:
        if not self.enabled:
            return
        try:
            client = await self._client()
            await client.set(
                self._user_profile_key(user_id, org_id),
                json.dumps(data, default=str),
                ex=ttl or settings.CACHE_TTL_METADATA_SECONDS,
            )
        except Exception:
            pass

    async def invalidate_user_profile(self, user_id: uuid.UUID, org_id: uuid.UUID) -> None:
        try:
            client = await self._client()
            await client.delete(self._user_profile_key(user_id, org_id))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Distributed Locks (Worker Deduplication)
    # ------------------------------------------------------------------
    async def acquire_lock(self, lock_name: str, ttl_seconds: int = 300) -> bool:
        try:
            client = await self._client()
            key = f"{_KEY_PREFIX}:lock:{lock_name}"
            acquired = await client.set(key, "1", ex=ttl_seconds, nx=True)
            return bool(acquired)
        except Exception as exc:
            logger.debug(f"Lock acquisition fallback for {lock_name}: {exc}")
            return True

    async def release_lock(self, lock_name: str) -> None:
        try:
            client = await self._client()
            key = f"{_KEY_PREFIX}:lock:{lock_name}"
            await client.delete(key)
        except Exception:
            pass


cache_service = CacheService()
