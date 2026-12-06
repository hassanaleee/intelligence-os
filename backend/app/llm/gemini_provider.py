"""Google Gemini LLM provider behind BaseLLMProvider."""
import asyncio
import logging
import time
from typing import AsyncIterator, List, Optional
import google.generativeai as genai

from app.core.config import settings
from app.llm.base import (
    BaseLLMProvider,
    LLMGenerationConfig,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMStreamChunk,
)

logger = logging.getLogger(__name__)


def sanitize_gemini_model_name(model_name: Optional[str]) -> str:
    if not model_name:
        return "gemini-2.5-flash"
    cleaned = model_name.strip().strip("'\"")
    if cleaned.lower().startswith("models/"):
        cleaned = cleaned[7:]
    return cleaned or "gemini-2.5-flash"


class GeminiProvider(BaseLLMProvider):
    """Gemini provider preserving fallback model resolution."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None,
        max_retries: Optional[int] = None,
    ):
        cleaned = sanitize_gemini_model_name(default_model or settings.GEMINI_MODEL)
        super().__init__(default_model=cleaned, max_retries=max_retries)
        self.api_key = (api_key or settings.GEMINI_API_KEY or "").strip()

    def _split_messages(self, messages: List[LLMMessage]) -> tuple[str, str]:
        system_parts = [m.content for m in messages if m.role == "system"]
        user_parts = [m.content for m in messages if m.role != "system"]
        return "\n".join(system_parts), "\n\n".join(user_parts)

    async def generate(
        self,
        messages: List[LLMMessage],
        config: Optional[LLMGenerationConfig] = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMProviderError("GEMINI_API_KEY is not configured.")

        genai.configure(api_key=self.api_key)
        cfg = config or LLMGenerationConfig(model=self.default_model)
        primary = sanitize_gemini_model_name(cfg.model or self.default_model)
        models_to_try = [primary]
        for fb in ("gemini-2.5-flash", "gemini-flash-latest"):
            clean_fb = sanitize_gemini_model_name(fb)
            if clean_fb not in models_to_try:
                models_to_try.append(clean_fb)

        system_instruction, prompt = self._split_messages(messages)
        last_exc: Optional[Exception] = None
        t0 = time.perf_counter()

        for m_name in models_to_try:
            try:
                model_obj = genai.GenerativeModel(
                    m_name,
                    system_instruction=system_instruction or None,
                )
                response = await asyncio.to_thread(model_obj.generate_content, prompt)
                if response and response.text:
                    return LLMResponse(
                        content=response.text.strip(),
                        model=m_name,
                        provider=self.provider_name,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
            except Exception as exc:
                last_exc = exc
                err_lower = str(exc).lower()
                if "429" in err_lower or "quota" in err_lower or "rate limit" in err_lower:
                    logger.info(f"Gemini model '{m_name}' rate limited; trying fallback...")
                    continue
                logger.warning(f"Gemini model '{m_name}' failed: {exc}")
                continue

        if last_exc is not None:
            if "429" in str(last_exc) or "quota" in str(last_exc).lower():
                raise LLMRateLimitError(str(last_exc)) from last_exc
            raise LLMProviderError(f"Gemini generation failed: {last_exc}") from last_exc
        raise LLMProviderError("Gemini returned an empty response.")

    async def stream(
        self,
        messages: List[LLMMessage],
        config: Optional[LLMGenerationConfig] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        resp = await self.generate(messages, config=config)
        if resp.content:
            yield LLMStreamChunk(delta=resp.content, done=False)
        yield LLMStreamChunk(delta="", done=True, finish_reason="stop")
