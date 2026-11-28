"""Ollama local LLM provider supporting synchronous chat and NDJSON token streaming."""
import json
import logging
import time
from typing import AsyncIterator, List, Optional
import httpx

from app.core.config import settings
from app.llm.base import (
    BaseLLMProvider,
    LLMConnectionError,
    LLMGenerationConfig,
    LLMMessage,
    LLMProviderError,
    LLMResponse,
    LLMStreamChunk,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)


class OllamaProvider(BaseLLMProvider):
    """Local inference provider communicating with Ollama /api/chat."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        max_retries: Optional[int] = None,
    ):
        super().__init__(
            default_model=default_model or settings.LLM_MODEL,
            max_retries=max_retries,
        )
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")

    def _build_payload(
        self,
        messages: List[LLMMessage],
        config: LLMGenerationConfig,
        stream: bool,
    ) -> dict:
        model = config.model or self.default_model
        options = {
            "temperature": config.temperature,
            "num_predict": config.max_tokens,
        }
        if config.stop:
            options["stop"] = config.stop
        if config.extra_options:
            options.update(config.extra_options)

        return {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
            "options": options,
        }

    async def generate(
        self,
        messages: List[LLMMessage],
        config: Optional[LLMGenerationConfig] = None,
    ) -> LLMResponse:
        cfg = config or LLMGenerationConfig(model=self.default_model)
        model = cfg.model or self.default_model
        url = f"{self.base_url}/api/chat"
        payload = self._build_payload(messages, cfg, stream=False)

        async def _call() -> LLMResponse:
            t0 = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=cfg.timeout_seconds) as client:
                    res = await client.post(url, json=payload)
            except httpx.ConnectError as exc:
                raise LLMConnectionError(
                    f"Cannot connect to Ollama at {self.base_url}. Ensure Ollama daemon is running. Error: {exc}"
                ) from exc
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(f"Ollama request timed out after {cfg.timeout_seconds}s") from exc
            except httpx.HTTPError as exc:
                raise LLMProviderError(f"Ollama HTTP error: {exc}") from exc

            if res.status_code != 200:
                raise LLMProviderError(f"Ollama returned HTTP {res.status_code}: {res.text}")

            data = res.json()
            content = (data.get("message") or {}).get("content", "").strip()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                content=content,
                model=model,
                provider=self.provider_name,
                prompt_tokens=data.get("prompt_eval_count"),
                completion_tokens=data.get("eval_count"),
                latency_ms=round(latency_ms, 2),
                finish_reason=data.get("done_reason"),
            )

        return await self._with_retries("generate", _call)

    async def stream(
        self,
        messages: List[LLMMessage],
        config: Optional[LLMGenerationConfig] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        cfg = config or LLMGenerationConfig(model=self.default_model)
        url = f"{self.base_url}/api/chat"
        payload = self._build_payload(messages, cfg, stream=True)

        try:
            async with httpx.AsyncClient(timeout=cfg.timeout_seconds) as client:
                async with client.stream("POST", url, json=payload) as res:
                    if res.status_code != 200:
                        body = await res.aread()
                        raise LLMProviderError(
                            f"Ollama stream returned HTTP {res.status_code}: {body.decode('utf-8', errors='ignore')}"
                        )
                    async for line in res.aiter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        delta = (data.get("message") or {}).get("content", "")
                        done = bool(data.get("done", False))
                        yield LLMStreamChunk(
                            delta=delta,
                            done=done,
                            finish_reason=data.get("done_reason") if done else None,
                        )
        except httpx.ConnectError as exc:
            raise LLMConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. Error: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Ollama stream timed out after {cfg.timeout_seconds}s") from exc

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                res = await client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except Exception:
            return False
