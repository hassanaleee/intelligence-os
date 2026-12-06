import json
from pathlib import Path
from typing import List, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    PROJECT_NAME: str = "Intelligence OS"
    VERSION: str = "0.2.0"
    API_V1_STR: str = "/api/v1"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True

    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [i.strip() for i in v.split(",") if i.strip()]
        elif isinstance(v, (list, tuple)):
            return [str(i) for i in v]
        return ["http://localhost:3000"]

    # PostgreSQL Database & Connection Pooling
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_DB: str = "intelligence_os"
    DATABASE_URL: str = (
        "postgresql+asyncpg://postgres:postgres@localhost:5432/intelligence_os"
    )
    SYNC_DATABASE_URL: str = (
        "postgresql://postgres:postgres@localhost:5432/intelligence_os"
    )
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_POOL_TIMEOUT: int = 30
    DB_POOL_RECYCLE: int = 1800
    ENABLE_POSTGRES_RLS: bool = True

    # Redis Cache & Message Broker
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_POOL_MAX_CONNECTIONS: int = 50
    REDIS_SOCKET_TIMEOUT: float = 0.25

    # Caching TTLs (seconds)
    CACHE_ENABLED: bool = True
    CACHE_TTL_RETRIEVAL_SECONDS: int = 300
    CACHE_TTL_EMBEDDING_SECONDS: int = 3600
    CACHE_TTL_METADATA_SECONDS: int = 300

    # Background Task Queue (ARQ + Redis)
    TASK_QUEUE_MODE: str = "auto"  # 'auto' (ARQ if Redis up else inline fallback), 'arq', 'inline'
    ARQ_MAX_JOBS: int = 8
    ARQ_JOB_TIMEOUT_SECONDS: int = 600
    ARQ_MAX_TRIES: int = 3
    ARQ_RETRY_DELAY_SECONDS: int = 5

    # Security & JWT
    JWT_SECRET_KEY: str = "dev-secret-key-change-this-in-production-min-32-chars-long"
    JWT_ALGORITHM: str = "HS256"
    JWT_ISSUER: str = "intelligence-os"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # Document Storage & Ingestion Limits
    UPLOAD_DIR: str = "uploads"
    MAX_UPLOAD_SIZE_BYTES: int = 20 * 1024 * 1024  # 20MB limit
    ALLOWED_EXTENSIONS: List[str] = [".pdf"]
    DEDUPLICATE_BY_CONTENT_HASH: bool = True

    # AI Vector Embeddings & Hybrid Retrieval
    OPENAI_API_KEY: str = ""
    COHERE_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    EMBEDDING_PROVIDER: str = "local"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384
    EMBEDDING_BATCH_SIZE: int = 64
    RRF_K: int = 60
    RRF_VECTOR_WEIGHT: float = 0.5
    RETRIEVAL_CANDIDATE_MULTIPLIER: int = 2
    HNSW_EF_SEARCH: int = 64
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # LLM Provider Abstraction & Generation Settings
    LLM_PROVIDER: str = "ollama"  # 'ollama', 'vllm', 'openai', 'gemini', 'mock'
    LLM_MODEL: str = "llama3.2:1b"
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    VLLM_BASE_URL: str = ""
    VLLM_API_KEY: str = "EMPTY"
    OPENAI_BASE_URL: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 256
    LLM_TIMEOUT_SECONDS: float = 120.0
    LLM_MAX_RETRIES: int = 2
    LLM_STREAMING_ENABLED: bool = True

    # Reranking & Guardrails
    RERANKER_PROVIDER: str = "auto"  # 'auto', 'cohere', 'local', 'deterministic'
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANK_TOP_K: int = 5
    MAX_CONTEXT_TOKENS: int = 2000
    GUARDRAIL_SCORE_THRESHOLD: float = 0.45
    SIMILARITY_SCORE_THRESHOLD: float = 0.45
    INSUFFICIENT_EVIDENCE_PHRASE: str = (
        "I cannot find sufficient evidence in the organization's documents to answer this question."
    )

    # Observability & Telemetry
    LOG_FORMAT: str = "text"  # 'text' or 'json'
    LOG_LEVEL: str = "INFO"
    METRICS_ENABLED: bool = True
    OTEL_ENABLED: bool = False
    OTEL_SERVICE_NAME: str = "intelligence-os-api"
    OTEL_EXPORTER_OTLP_ENDPOINT: str = ""

    @property
    def upload_path(self) -> Path:
        path = Path(self.UPLOAD_DIR)
        if not path.is_absolute():
            backend_dir = Path(__file__).resolve().parent.parent.parent
            path = backend_dir / self.UPLOAD_DIR
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
settings.upload_path
