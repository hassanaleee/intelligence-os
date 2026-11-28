"""Base interfaces, normalized schemas, exceptions, and retry utilities for LLM providers."""
from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import logging
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, TypeVar

from app.core.config import settings

logger = logging.getLogger(__name__)
T = TypeVar("T")


class LLMProviderError(RuntimeError):
    """Base error raised by LLM provider implementations."""


class LLMConnectionError(LLMProviderError):
    """Raised when the provider endpoint cannot be reached."""


class LLMTimeoutError(LLMProviderError):
    """Raised when an LLM request exceeds configured timeout."""


class LLMRateLimitError(LLMProviderError):
    """Raised when an LLM provider rate-limits or exhausts quota."""


@dataclass
class LLMMessage:
    role: str
    content: str


@dataclass
class LLMGenerationConfig:
    model: Optional[str] = None
    temperature: float = settings.LLM_TEMPERATURE
    max_tokens: int = settings.LLM_MAX_TOKENS
    stop: List[str] = field(default_factory=lambda: ["\n\n\n", "Question:", "User:"])
    timeout_seconds: float = settings.LLM_TIMEOUT_SECONDS
    extra_options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency_ms: float = 0.0
    finish_reason: Optional[str] = None


@dataclass
class LLMStreamChunk:
    delta: str
    done: bool = False
    finish_reason: Optional[str] = None


class BaseLLMProvider(ABC):
    """Abstract provider interface decoupling RAG from any specific LLM backend."""

    provider_name: str = "base"

    def __init__(self, default_model: str, max_retries: Optional[int] = None):
        self.default_model = default_model
        self.max_retries = (
            max_retries if max_retries is not None else settings.LLM_MAX_RETRIES
        )

    @abstractmethod
    async def generate(
        self,
        messages: List[LLMMessage],
        config: Optional[LLMGenerationConfig] = None,
    ) -> LLMResponse:
        """Execute a complete non-streaming chat completion."""
        raise NotImplementedError

    @abstractmethod
    async def stream(
        self,
        messages: List[LLMMessage],
        config: Optional[LLMGenerationConfig] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream incremental tokens from chat completion."""
        raise NotImplementedError

    async def health_check(self) -> bool:
        """Optional readiness probe for provider connectivity."""
        return True

    async def _with_retries(
        self,
        op_name: str,
        fn: Callable[[], Awaitable[T]],
    ) -> T:
        """Retries transient connection, timeout, or rate-limit errors with backoff."""
        attempts = max(1, self.max_retries + 1)
        last_exc: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                return await fn()
            except (LLMConnectionError, LLMTimeoutError, LLMRateLimitError) as exc:
                last_exc = exc
                if attempt >= attempts:
                    break
                delay = min(4.0, 0.5 * (2 ** (attempt - 1)))
                logger.warning(
                    f"[{self.provider_name}] {op_name} transient failure "
                    f"(attempt {attempt}/{attempts}): {exc}. Retrying in {delay:.1f}s..."
                )
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc
