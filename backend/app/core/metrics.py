"""Prometheus observability metrics for Intelligence OS API and background workers."""
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

HTTP_REQUESTS_TOTAL = Counter(
    "ios_http_requests_total",
    "Total HTTP requests handled by Intelligence OS API",
    ["method", "path", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "ios_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

DOCUMENT_PROCESSING_DURATION_SECONDS = Histogram(
    "ios_document_processing_duration_seconds",
    "Background document ingestion & embedding duration in seconds",
    ["status"],
    buckets=(0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0),
)

DOCUMENT_JOBS_TOTAL = Counter(
    "ios_document_jobs_total",
    "Total document processing jobs by final outcome",
    ["status"],
)

EMBEDDING_DURATION_SECONDS = Histogram(
    "ios_embedding_duration_seconds",
    "Embedding generation latency in seconds",
    ["provider", "cached"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

RETRIEVAL_DURATION_SECONDS = Histogram(
    "ios_retrieval_duration_seconds",
    "Hybrid retrieval query latency in seconds",
    ["dialect", "cache_hit"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

LLM_GENERATION_DURATION_SECONDS = Histogram(
    "ios_llm_generation_duration_seconds",
    "LLM response generation latency in seconds",
    ["provider", "model", "status"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0),
)

BACKGROUND_JOB_FAILURES_TOTAL = Counter(
    "ios_background_job_failures_total",
    "Total failed background jobs",
    ["job_type"],
)

CACHE_OPERATIONS_TOTAL = Counter(
    "ios_cache_operations_total",
    "Cache hits and misses by namespace",
    ["namespace", "outcome"],
)

QUEUE_BACKLOG_GAUGE = Gauge(
    "ios_queue_backlog",
    "Current queued background job count in Redis/ARQ",
    ["queue_name"],
)

DB_HEALTH_GAUGE = Gauge(
    "ios_db_health",
    "Database health status (1=healthy, 0=unhealthy)",
    ["component"],
)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Returns serialized Prometheus metrics payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
