from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from app.core.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


_JSON_VARIANT = JSON().with_variant(JSONB(astext_type=Text()), "postgresql")


class EvalDataset(Base):
    """Tenant-scoped custom RAG evaluation benchmark dataset."""

    __tablename__ = "eval_datasets"
    __table_args__ = (
        UniqueConstraint("org_id", "name", name="uq_eval_datasets_org_name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    version: Mapped[str] = mapped_column(String(50), default="1.0.0", server_default="1.0.0", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
        nullable=False,
    )

    test_cases = relationship("EvalTestCase", back_populates="dataset", cascade="all, delete-orphan")


class EvalTestCase(Base):
    """Persisted benchmark test case belonging to an EvalDataset."""

    __tablename__ = "eval_test_cases"
    __table_args__ = (
        Index("ix_eval_test_cases_dataset_case", "dataset_id", "case_identifier"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True
    )
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("eval_datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    case_identifier: Mapped[str] = mapped_column(String(100), nullable=False)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    query_type: Mapped[str] = mapped_column(
        String(50), default="single_hop", server_default="single_hop", nullable=False
    )
    expected_behavior: Mapped[str] = mapped_column(
        String(20), default="answer", server_default="answer", nullable=False
    )
    ground_truth_answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    key_facts: Mapped[List[str]] = mapped_column(_JSON_VARIANT, default=list, nullable=False)
    ground_truth_evidence: Mapped[List[Dict[str, Any]]] = mapped_column(_JSON_VARIANT, default=list, nullable=False)
    conversation_history: Mapped[List[Dict[str, Any]]] = mapped_column(_JSON_VARIANT, default=list, nullable=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(_JSON_VARIANT, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
        nullable=False,
    )

    dataset = relationship("EvalDataset", back_populates="test_cases")


class EvalRun(Base):
    """Tenant-scoped RAG benchmark evaluation run."""

    __tablename__ = "eval_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("eval_datasets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    dataset_version: Mapped[str] = mapped_column(
        String(50), default="1.0.0", server_default="1.0.0", nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(50), default="PENDING", server_default="PENDING", nullable=False, index=True
    )
    llm_provider: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    llm_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    embedding_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    reranker_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    total_test_cases: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    passed_test_cases: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    progress_current: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    progress_total: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    recall_at_3: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    recall_at_5: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mrr: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ndcg_at_5: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    citation_precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    citation_coverage: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    correct_refusal_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    false_refusal_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mean_faithfulness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mean_correctness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mean_completeness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mean_citation_correctness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mean_latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latency_p95_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    config_snapshot: Mapped[Dict[str, Any]] = mapped_column(_JSON_VARIANT, default=dict, nullable=False)
    summary_metrics: Mapped[Dict[str, Any]] = mapped_column(_JSON_VARIANT, default=dict, nullable=False)
    regression_summary: Mapped[Dict[str, Any]] = mapped_column(_JSON_VARIANT, default=dict, nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, server_default=func.now(), nullable=False
    )

    results = relationship("EvalRunResult", back_populates="run", cascade="all, delete-orphan")


class EvalRunResult(Base):
    """Per-test-case evaluation outcome for an EvalRun."""

    __tablename__ = "eval_run_results"
    __table_args__ = (
        Index("ix_eval_run_results_run_id_test_case_id", "run_id", "test_case_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("eval_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    test_case_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    query_type: Mapped[str] = mapped_column(String(50), nullable=False)
    expected_behavior: Mapped[str] = mapped_column(String(20), nullable=False)
    generated_answer: Mapped[str] = mapped_column(Text, default="", server_default="", nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", nullable=False, index=True)
    is_refusal: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", nullable=False)
    recall_at_3: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    recall_at_5: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mrr: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ndcg_at_5: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    citation_precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    citation_coverage: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    faithfulness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    correctness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    completeness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    citation_correctness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    retrieved_candidates: Mapped[List[Dict[str, Any]]] = mapped_column(_JSON_VARIANT, default=list, nullable=False)
    reranked_candidates: Mapped[List[Dict[str, Any]]] = mapped_column(_JSON_VARIANT, default=list, nullable=False)
    citations: Mapped[List[Dict[str, Any]]] = mapped_column(_JSON_VARIANT, default=list, nullable=False)
    trace_data: Mapped[Dict[str, Any]] = mapped_column(_JSON_VARIANT, default=dict, nullable=False)
    judge_output: Mapped[Dict[str, Any]] = mapped_column(_JSON_VARIANT, default=dict, nullable=False)
    failure_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, server_default=func.now(), nullable=False
    )

    run = relationship("EvalRun", back_populates="results")
