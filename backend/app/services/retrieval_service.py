from collections import Counter
from dataclasses import dataclass
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.metrics import RETRIEVAL_DURATION_SECONDS
from app.core.telemetry import trace_span
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.services.cache_service import cache_service
from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)


@dataclass
class SearchResultItem:
    """Represents a single fused search result."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    page_number: Optional[int]
    section_heading: Optional[str]
    content: str
    score: float
    vector_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    rerank_score: Optional[float] = None

    def to_cache_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": str(self.chunk_id),
            "document_id": str(self.document_id),
            "document_title": self.document_title,
            "page_number": self.page_number,
            "section_heading": self.section_heading,
            "content": self.content,
            "score": self.score,
            "vector_rank": self.vector_rank,
            "keyword_rank": self.keyword_rank,
            "rerank_score": self.rerank_score,
        }

    @classmethod
    def from_cache_dict(cls, data: Dict[str, Any]) -> "SearchResultItem":
        return cls(
            chunk_id=uuid.UUID(data["chunk_id"]),
            document_id=uuid.UUID(data["document_id"]),
            document_title=data["document_title"],
            page_number=data.get("page_number"),
            section_heading=data.get("section_heading"),
            content=data["content"],
            score=float(data["score"]),
            vector_rank=data.get("vector_rank"),
            keyword_rank=data.get("keyword_rank"),
            rerank_score=data.get("rerank_score"),
        )


def compute_cosine_distance(vec1: List[float], vec2: List[float]) -> float:
    """Compute cosine distance (1.0 - cosine_similarity)."""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 1.0
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 1.0
    similarity = max(-1.0, min(1.0, dot / (norm1 * norm2)))
    return 1.0 - similarity


STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "and", "or", "but", "for", "with", "this", "that", "these", "those",
    "is", "are", "was", "were", "been", "being", "have", "has", "had", "does",
    "did", "doing", "would", "should", "could", "from", "into", "during",
    "before", "after", "above", "below", "to", "of", "in", "on", "at", "by",
    "an", "a", "it", "its", "they", "them", "their", "tell", "me", "about",
    "without",
}


def compute_keyword_score(content: str, query: str) -> float:
    """Compute term frequency keyword score with stopword filtering and 4-char prefix fallback."""
    if not content or not query:
        return 0.0

    query_terms = [
        t for t in re.findall(r"\w+", query.lower())
        if len(t) > 1 and t not in STOPWORDS
    ]
    if not query_terms:
        return 0.0

    doc_tokens = [
        w for w in re.findall(r"\w+", content.lower())
        if len(w) > 1 and w not in STOPWORDS
    ]
    if not doc_tokens:
        return 0.0

    doc_counts = Counter(doc_tokens)
    long_doc_prefixes = {w[:4] for w in doc_counts if len(w) >= 5}

    score = 0.0
    for term in query_terms:
        matches = doc_counts.get(term, 0)
        if matches > 0:
            score += matches * 2.0
        elif len(term) >= 5 and term[:4] in long_doc_prefixes:
            score += 0.5

    return score


class RetrievalService:
    """
    Hybrid Search Retrieval Service combining dense pgvector HNSW embeddings,
    PostgreSQL full-text search (ts_rank_cd), Reciprocal Rank Fusion (RRF),
    metadata filtering, and tenant-isolated Redis caching.
    """

    def __init__(self, rrf_k: int = settings.RRF_K):
        self.rrf_k = rrf_k

    @staticmethod
    def _apply_metadata_filters(
        stmt,
        document_ids: Optional[List[uuid.UUID]] = None,
        section_heading: Optional[str] = None,
        page_numbers: Optional[List[int]] = None,
        latest_only: bool = True,
    ):
        stmt = stmt.where(Document.status == DocumentStatus.COMPLETED)
        if latest_only:
            stmt = stmt.where(Document.is_latest.is_(True))
        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
        if page_numbers:
            stmt = stmt.where(DocumentChunk.page_number.in_(page_numbers))
        if section_heading and section_heading.strip():
            stmt = stmt.where(
                DocumentChunk.section_heading.ilike(f"%{section_heading.strip()}%")
            )
        return stmt

    async def _vector_search_postgres(
        self,
        db: AsyncSession,
        org_id: uuid.UUID,
        query_embedding: List[float],
        limit: int,
        document_ids: Optional[List[uuid.UUID]] = None,
        section_heading: Optional[str] = None,
        page_numbers: Optional[List[int]] = None,
        latest_only: bool = True,
    ) -> List[Tuple[DocumentChunk, str]]:
        """PostgreSQL native vector search using pgvector cosine_distance operator (<=>) and HNSW ef_search."""
        ef_search = max(16, min(400, int(settings.HNSW_EF_SEARCH)))
        try:
            await db.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search};"))
        except Exception:
            pass

        stmt = (
            select(DocumentChunk, Document.title)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                DocumentChunk.org_id == org_id,
                DocumentChunk.embedding.isnot(None),
            )
        )
        stmt = self._apply_metadata_filters(
            stmt,
            document_ids=document_ids,
            section_heading=section_heading,
            page_numbers=page_numbers,
            latest_only=latest_only,
        )
        stmt = stmt.order_by(DocumentChunk.embedding.cosine_distance(query_embedding)).limit(limit)
        res = await db.execute(stmt)
        return [(row[0], row[1]) for row in res.all()]

    async def _keyword_search_postgres(
        self,
        db: AsyncSession,
        org_id: uuid.UUID,
        query: str,
        limit: int,
        document_ids: Optional[List[uuid.UUID]] = None,
        section_heading: Optional[str] = None,
        page_numbers: Optional[List[int]] = None,
        latest_only: bool = True,
    ) -> List[Tuple[DocumentChunk, str]]:
        """PostgreSQL native full-text search using to_tsvector, plainto_tsquery, and ts_rank_cd."""
        ts_vector = func.to_tsvector("english", DocumentChunk.content)
        ts_query = func.plainto_tsquery("english", query)
        rank_expr = func.ts_rank_cd(ts_vector, ts_query)

        stmt = (
            select(DocumentChunk, Document.title)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                DocumentChunk.org_id == org_id,
                ts_vector.op("@@")(ts_query),
            )
        )
        stmt = self._apply_metadata_filters(
            stmt,
            document_ids=document_ids,
            section_heading=section_heading,
            page_numbers=page_numbers,
            latest_only=latest_only,
        )
        stmt = stmt.order_by(rank_expr.desc()).limit(limit)
        res = await db.execute(stmt)
        return [(row[0], row[1]) for row in res.all()]

    async def _vector_search_fallback(
        self,
        db: AsyncSession,
        org_id: uuid.UUID,
        query_embedding: List[float],
        limit: int,
        document_ids: Optional[List[uuid.UUID]] = None,
        section_heading: Optional[str] = None,
        page_numbers: Optional[List[int]] = None,
        latest_only: bool = True,
    ) -> List[Tuple[DocumentChunk, str]]:
        """Dialect-agnostic in-memory vector cosine distance search."""
        stmt = (
            select(DocumentChunk, Document.title)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                DocumentChunk.org_id == org_id,
                DocumentChunk.embedding.isnot(None),
            )
        )
        stmt = self._apply_metadata_filters(
            stmt,
            document_ids=document_ids,
            section_heading=section_heading,
            page_numbers=page_numbers,
            latest_only=latest_only,
        )
        res = await db.execute(stmt)
        candidates = res.all()

        scored = []
        for chunk, title in candidates:
            if chunk.embedding is not None:
                raw_emb = (
                    chunk.embedding.tolist()
                    if hasattr(chunk.embedding, "tolist")
                    else list(chunk.embedding)
                )
                dist = compute_cosine_distance(raw_emb, query_embedding)
                scored.append((dist, chunk, title))

        scored.sort(key=lambda x: x[0])
        return [(item[1], item[2]) for item in scored[:limit]]

    async def _keyword_search_fallback(
        self,
        db: AsyncSession,
        org_id: uuid.UUID,
        query: str,
        limit: int,
        document_ids: Optional[List[uuid.UUID]] = None,
        section_heading: Optional[str] = None,
        page_numbers: Optional[List[int]] = None,
        latest_only: bool = True,
    ) -> List[Tuple[DocumentChunk, str]]:
        """Dialect-agnostic keyword search with term frequency ranking."""
        stmt = (
            select(DocumentChunk, Document.title)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(DocumentChunk.org_id == org_id)
        )
        stmt = self._apply_metadata_filters(
            stmt,
            document_ids=document_ids,
            section_heading=section_heading,
            page_numbers=page_numbers,
            latest_only=latest_only,
        )
        res = await db.execute(stmt)
        candidates = res.all()

        scored = []
        for chunk, title in candidates:
            score = compute_keyword_score(chunk.content, query)
            if score > 0:
                scored.append((score, chunk, title))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(item[1], item[2]) for item in scored[:limit]]

    async def hybrid_search(
        self,
        db: AsyncSession,
        org_id: uuid.UUID,
        query: str,
        top_k: int = 10,
        vector_weight: Optional[float] = None,
        document_ids: Optional[List[uuid.UUID]] = None,
        section_heading: Optional[str] = None,
        page_numbers: Optional[List[int]] = None,
        latest_only: bool = True,
        use_cache: bool = True,
    ) -> List[SearchResultItem]:
        """
        Executes vector and keyword search branches scoped to org_id with optional
        metadata filters, fuses candidates via RRF, and caches per-org results in Redis.
        """
        t0 = time.perf_counter()
        eff_weight = (
            settings.RRF_VECTOR_WEIGHT if vector_weight is None else vector_weight
        )
        filter_payload = {
            "document_ids": [str(d) for d in document_ids] if document_ids else None,
            "section_heading": section_heading,
            "page_numbers": page_numbers,
            "latest_only": latest_only,
        }

        with trace_span("retrieval.hybrid_search", {"org_id": str(org_id), "top_k": top_k}):
            if use_cache:
                cached = await cache_service.get_retrieval_results(
                    org_id=org_id,
                    query=query,
                    top_k=top_k,
                    vector_weight=eff_weight,
                    filters=filter_payload,
                )
                if cached is not None:
                    RETRIEVAL_DURATION_SECONDS.labels(dialect="cache", cache_hit="true").observe(
                        time.perf_counter() - t0
                    )
                    return [SearchResultItem.from_cache_dict(item) for item in cached]

            branch_limit = top_k * max(1, settings.RETRIEVAL_CANDIDATE_MULTIPLIER)
            query_embedding = await embedding_service.generate_embedding(query)

            conn = await db.connection()
            dialect_name = conn.dialect.name
            is_postgres = dialect_name == "postgresql"

            # Vector branch
            if is_postgres:
                try:
                    vector_results = await self._vector_search_postgres(
                        db,
                        org_id,
                        query_embedding,
                        branch_limit,
                        document_ids=document_ids,
                        section_heading=section_heading,
                        page_numbers=page_numbers,
                        latest_only=latest_only,
                    )
                except Exception as exc:
                    logger.warning(f"Postgres vector search failed, using fallback: {exc}")
                    vector_results = await self._vector_search_fallback(
                        db,
                        org_id,
                        query_embedding,
                        branch_limit,
                        document_ids=document_ids,
                        section_heading=section_heading,
                        page_numbers=page_numbers,
                        latest_only=latest_only,
                    )
            else:
                vector_results = await self._vector_search_fallback(
                    db,
                    org_id,
                    query_embedding,
                    branch_limit,
                    document_ids=document_ids,
                    section_heading=section_heading,
                    page_numbers=page_numbers,
                    latest_only=latest_only,
                )

            # Keyword branch
            if is_postgres:
                try:
                    keyword_results = await self._keyword_search_postgres(
                        db,
                        org_id,
                        query,
                        branch_limit,
                        document_ids=document_ids,
                        section_heading=section_heading,
                        page_numbers=page_numbers,
                        latest_only=latest_only,
                    )
                except Exception as exc:
                    logger.warning(f"Postgres FTS search failed, using fallback: {exc}")
                    keyword_results = await self._keyword_search_fallback(
                        db,
                        org_id,
                        query,
                        branch_limit,
                        document_ids=document_ids,
                        section_heading=section_heading,
                        page_numbers=page_numbers,
                        latest_only=latest_only,
                    )
            else:
                keyword_results = await self._keyword_search_fallback(
                    db,
                    org_id,
                    query,
                    branch_limit,
                    document_ids=document_ids,
                    section_heading=section_heading,
                    page_numbers=page_numbers,
                    latest_only=latest_only,
                )

            # Reciprocal Rank Fusion (RRF)
            candidates: Dict[uuid.UUID, Dict[str, Any]] = {}
            keyword_weight = 1.0 - eff_weight

            for rank, (chunk, title) in enumerate(vector_results, start=1):
                chunk_id = chunk.id
                rrf_contrib = eff_weight / (self.rrf_k + rank)
                if chunk_id not in candidates:
                    candidates[chunk_id] = {
                        "chunk": chunk,
                        "title": title,
                        "score": rrf_contrib,
                        "vector_rank": rank,
                        "keyword_rank": None,
                    }
                else:
                    candidates[chunk_id]["score"] += rrf_contrib
                    candidates[chunk_id]["vector_rank"] = rank

            for rank, (chunk, title) in enumerate(keyword_results, start=1):
                chunk_id = chunk.id
                rrf_contrib = keyword_weight / (self.rrf_k + rank)
                if chunk_id not in candidates:
                    candidates[chunk_id] = {
                        "chunk": chunk,
                        "title": title,
                        "score": rrf_contrib,
                        "vector_rank": None,
                        "keyword_rank": rank,
                    }
                else:
                    candidates[chunk_id]["score"] += rrf_contrib
                    candidates[chunk_id]["keyword_rank"] = rank

            sorted_candidates = sorted(
                candidates.values(),
                key=lambda x: x["score"],
                reverse=True,
            )

            fused_results: List[SearchResultItem] = []
            for item in sorted_candidates[:top_k]:
                chunk: DocumentChunk = item["chunk"]
                fused_results.append(
                    SearchResultItem(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        document_title=item["title"],
                        page_number=chunk.page_number,
                        section_heading=chunk.section_heading,
                        content=chunk.content,
                        score=round(item["score"], 6),
                        vector_rank=item["vector_rank"],
                        keyword_rank=item["keyword_rank"],
                    )
                )

            if use_cache:
                await cache_service.set_retrieval_results(
                    org_id=org_id,
                    query=query,
                    top_k=top_k,
                    vector_weight=eff_weight,
                    items=[r.to_cache_dict() for r in fused_results],
                    filters=filter_payload,
                )

            RETRIEVAL_DURATION_SECONDS.labels(dialect=dialect_name, cache_hit="false").observe(
                time.perf_counter() - t0
            )
            return fused_results


# Global singleton retrieval service
retrieval_service = RetrievalService()
