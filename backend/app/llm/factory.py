"""Factory resolving configured LLM provider instances."""
from typing import Optional

from app.core.config import settings
from app.llm.base import BaseLLMProvider, LLMProviderError
from app.llm.gemini_provider import GeminiProvider
from app.llm.ollama_provider import OllamaProvider
from app.llm.openai_compatible_provider import OpenAICompatibleProvider


def get_llm_provider(
    provider_name: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Optional[BaseLLMProvider]:
    """
    Returns an initialized BaseLLMProvider for:
    - 'ollama' / 'local' (default local Ollama)
    - 'vllm' (self-hosted vLLM via OpenAI-compatible HTTP API)
    - 'openai' / 'openai_compatible' (OpenAI or custom base_url)
    - 'gemini' (Google Gemini)
    - 'mock' (returns None so RAGService uses its deterministic fallback)
    """
    name = (provider_name or settings.LLM_PROVIDER or "ollama").strip().lower()

    if name in ("ollama", "local"):
        return OllamaProvider(
            base_url=base_url or settings.OLLAMA_BASE_URL,
            default_model=model or settings.LLM_MODEL,
        )

    if name == "vllm":
        return OpenAICompatibleProvider(
            api_key=api_key or settings.VLLM_API_KEY or "EMPTY",
            base_url=base_url or settings.VLLM_BASE_URL or "http://127.0.0.1:8001/v1",
            default_model=model or settings.LLM_MODEL,
            provider_name="vllm",
        )

    if name in ("openai", "openai_compatible"):
        return OpenAICompatibleProvider(
            api_key=api_key or settings.OPENAI_API_KEY,
            base_url=base_url or settings.OPENAI_BASE_URL or None,
            default_model=model or settings.LLM_MODEL,
            provider_name=name,
        )

    if name == "gemini":
        return GeminiProvider(
            api_key=api_key or settings.GEMINI_API_KEY,
            default_model=model or settings.GEMINI_MODEL,
        )

    if name == "mock":
        return None

    raise LLMProviderError(
        f"Unsupported LLM_PROVIDER '{name}'. Supported: ollama, vllm, openai, openai_compatible, gemini, mock."
    )
