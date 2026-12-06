"""OpenAI and vLLM (OpenAI-compatible) LLM provider implementation."""
import logging
import time
from typing import AsyncIterator, List, Optional
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError

from app.core.config import settings
from app.llm.base import (
    BaseLLMProvider,
    LLMConnectionError,
    LLMGenerationConfig,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMStreamChunk,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)


class OpenAICompatibleProvider(BaseLLMProvider):
    """
    Provider for OpenAI API as well as self-hosted vLLM or other OpenAI-compatible
    inference servers (via configurable base_url).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        provider_name: str = "openai",
        max_retries: Optional[int] = None,
    ):
        self.provider_name = provider_name
        super().__init__(
            default_model=default_model or settings.LLM_MODEL,
            max_retries=max_retries,
        )
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or "").strip() or None
        self._client: Optional[AsyncOpenAI] = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            key = self.api_key or ("EMPTY" if self.base_url else "")
            if not key:
                raise LLMProviderError(
                    f"Provider '{self.provider_name}' requires an API key or base_url."
                )
            self._client = AsyncOpenAI(
                api_key=key,
                base_url=self.base_url,
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )
        return self._client

    async def generate(
        self,
        messages: List[LLMMessage],
        config: Optional[LLMGenerationConfig] = None,
    ) -> LLMResponse:
        cfg = config or LLMGenerationConfig(model=self.default_model)
        model = cfg.model or self.default_model
        client = self._get_client()

        async def _call() -> LLMResponse:
            t0 = time.perf_counter()
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": m.role, "content": m.content} for m in messages],
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                    stop=cfg.stop or None,
                    timeout=cfg.timeout_seconds,
                )
            except APITimeoutError as exc:
                raise LLMTimeoutError(f"{self.provider_name} timed out: {exc}") from exc
            except APIConnectionError as exc:
                raise LLMConnectionError(f"{self.provider_name} connection error: {exc}") from exc
            except RateLimitError as exc:
                raise LLMRateLimitError(f"{self.provider_name} rate limited: {exc}") from exc
            except Exception as exc:
                raise LLMProviderError(f"{self.provider_name} generation failed: {exc}") from exc

            choice = resp.choices[0]
            content = (choice.message.content or "").strip()
            usage = resp.usage
            return LLMResponse(
                content=content,
                model=model,
                provider=self.provider_name,
                prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                finish_reason=choice.finish_reason,
            )

        return await self._with_retries("generate", _call)

    async def stream(
        self,
        messages: List[LLMMessage],
        config: Optional[LLMGenerationConfig] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        cfg = config or LLMGenerationConfig(model=self.default_model)
        model = cfg.model or self.default_model
        client = self._get_client()

        try:
            stream_resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                stop=cfg.stop or None,
                stream=True,
                timeout=cfg.timeout_seconds,
            )
            async for chunk in stream_resp:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta.content or ""
                done = choice.finish_reason is not None
                yield LLMStreamChunk(
                    delta=delta,
                    done=done,
                    finish_reason=choice.finish_reason,
                )
        except APITimeoutError as exc:
            raise LLMTimeoutError(f"{self.provider_name} stream timed out: {exc}") from exc
        except APIConnectionError as exc:
            raise LLMConnectionError(f"{self.provider_name} stream connection error: {exc}") from exc
        except RateLimitError as exc:
            raise LLMRateLimitError(f"{self.provider_name} stream rate limited: {exc}") from exc
        except Exception as exc:
            raise LLMProviderError(f"{self.provider_name} streaming failed: {exc}") from exc
