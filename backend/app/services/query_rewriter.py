import logging
import os
import re
from typing import Any, Dict, List, Optional, Union
from openai import AsyncOpenAI

from app.core.config import settings
from app.llm.base import BaseLLMProvider, LLMGenerationConfig, LLMMessage
from app.llm.factory import get_llm_provider

logger = logging.getLogger(__name__)

PRONOUN_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|the system|the unit|the device)\b",
    re.IGNORECASE,
)


class QueryRewriterService:
    """
    Query Rewriting Service for contextual conversational RAG.
    Resolves coreferences and anaphora (e.g. 'what is its voltage?')
    via configured LLM provider or deterministic fallback.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
    ):
        self.api_key = api_key if api_key is not None else settings.OPENAI_API_KEY
        self.model = model or settings.LLM_MODEL
        self._explicit_provider = llm_provider
        self._client: Optional[AsyncOpenAI] = None

        if self.api_key and self.api_key.strip():
            try:
                self._client = AsyncOpenAI(api_key=self.api_key.strip())
            except Exception as exc:
                logger.warning(f"Failed to initialize OpenAI client in QueryRewriter: {exc}")

    def _resolve_provider(self) -> Optional[BaseLLMProvider]:
        if self._explicit_provider is not None:
            return self._explicit_provider
        provider_name = os.environ.get("LLM_PROVIDER", settings.LLM_PROVIDER).lower()
        if provider_name == "mock":
            return None
        if provider_name == "openai" and not (self.api_key or settings.OPENAI_API_KEY).strip():
            return None
        if provider_name == "gemini" and not (settings.GEMINI_API_KEY or "").strip():
            return None
        # Only use LLM for query rewriting when openai/vllm/gemini is explicitly active;
        # keep local small 1B Ollama fast and deterministic for coreference unless requested.
        if provider_name in ("openai", "openai_compatible", "vllm", "gemini"):
            return get_llm_provider(provider_name=provider_name, model=self.model)
        return None

    def _has_coreference(self, query: str) -> bool:
        """Checks if the query contains coreferential pronouns or ellipsis."""
        cleaned = query.strip()
        if PRONOUN_PATTERN.search(cleaned):
            return True
        if re.match(r"^(what|how|and)\s+(about|for)\b", cleaned, re.IGNORECASE):
            return True
        return False

    def _extract_subject_from_history(
        self,
        history: List[Union[Dict[str, Any], Any]],
    ) -> Optional[str]:
        """Extracts salient noun phrase or subject entity from previous messages."""
        valid_user_contents = []
        valid_assistant_contents = []
        skip_prev_user = False

        for item in reversed(history):
            if isinstance(item, dict):
                content = item.get("content", "")
                role = item.get("role", "")
            elif hasattr(item, "content"):
                content = getattr(item, "content", "")
                role = getattr(item, "role", "")
            else:
                content = ""
                role = ""

            if role == "assistant" and settings.INSUFFICIENT_EVIDENCE_PHRASE.lower() in content.lower():
                skip_prev_user = True
                continue

            if role == "user" and skip_prev_user:
                skip_prev_user = False
                continue

            skip_prev_user = False
            if content:
                if role == "user":
                    valid_user_contents.append(content)
                else:
                    valid_assistant_contents.append(content)

        for content in valid_user_contents:
            title_phrases = re.findall(r"\b[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+\b", content)
            if title_phrases:
                candidate = title_phrases[0].strip()
                candidate = re.sub(r"^(The|A|An)\s+", "", candidate, flags=re.IGNORECASE)
                if candidate:
                    return candidate

            match = re.search(
                r"(?:about|on|for|in the|in)\s+([A-Za-z0-9_\-\s]{3,30})",
                content,
                re.IGNORECASE,
            )
            if match:
                candidate = match.group(1).strip().strip("?.,!")
                candidate = re.sub(r"^(the|a|an)\s+", "", candidate, flags=re.IGNORECASE)
                if candidate:
                    return candidate

        for content in valid_assistant_contents:
            cleaned_content = re.sub(r"^#+[^\n]*$", "", content, flags=re.MULTILINE)
            title_phrases = re.findall(r"\b[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+\b", cleaned_content)
            if title_phrases:
                for candidate in title_phrases:
                    cand = re.sub(r"^(The|A|An)\s+", "", candidate, flags=re.IGNORECASE).strip()
                    if cand and cand.lower() not in {
                        "emergency shutdown",
                        "liquid nitrogen",
                        "insufficient evidence",
                    }:
                        return cand

        return None

    async def rewrite_query(
        self,
        query: str,
        conversation_history: Optional[List[Union[Dict[str, Any], Any]]] = None,
    ) -> str:
        """Rewrites a user question into a self-contained search query."""
        cleaned_query = query.strip()
        if not conversation_history:
            return cleaned_query

        if not self._has_coreference(cleaned_query):
            return cleaned_query

        provider = self._resolve_provider()
        if provider is not None:
            try:
                formatted_turns: List[LLMMessage] = []
                for turn in conversation_history[-6:]:
                    role = (
                        turn.get("role")
                        if isinstance(turn, dict)
                        else getattr(turn, "role", "user")
                    )
                    content = (
                        turn.get("content")
                        if isinstance(turn, dict)
                        else getattr(turn, "content", "")
                    )
                    if role in ("user", "assistant") and content:
                        formatted_turns.append(LLMMessage(role=role, content=content))

                if formatted_turns:
                    messages = [
                        LLMMessage(
                            role="system",
                            content=(
                                "You are a query rewriting module for enterprise RAG search. "
                                "Given the prior conversation context and the user's latest follow-up question, "
                                "rewrite the question into a single, self-contained search query resolving all pronouns "
                                "(e.g., 'it', 'its', 'their', 'this'). "
                                "Do NOT answer the question. Output ONLY the rewritten query text."
                            ),
                        ),
                        *formatted_turns,
                        LLMMessage(
                            role="user",
                            content=f"Rewrite this follow-up query to be self-contained: {cleaned_query}",
                        ),
                    ]
                    resp = await provider.generate(
                        messages,
                        config=LLMGenerationConfig(
                            model=self.model,
                            temperature=0.0,
                            max_tokens=60,
                            timeout_seconds=15.0,
                        ),
                    )
                    rewritten = resp.content.strip().strip('"')
                    if rewritten:
                        logger.info(f"LLM rewritten query: '{cleaned_query}' -> '{rewritten}'")
                        return rewritten
            except Exception as exc:
                logger.warning(f"LLM query rewriting failed ({exc}). Using deterministic fallback.")

        subject = self._extract_subject_from_history(conversation_history)
        if subject:
            rewritten = re.sub(r"\bits\b", f"{subject}'s", cleaned_query, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bit\b", subject, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(
                r"\b(this|that)\s+(system|unit|device|machine)\b",
                subject,
                rewritten,
                flags=re.IGNORECASE,
            )
            if rewritten == cleaned_query:
                rewritten = f"{cleaned_query} ({subject})"
            logger.info(f"Deterministic rewritten query: '{cleaned_query}' -> '{rewritten}'")
            return rewritten

        return cleaned_query


# Global singleton query rewriter
query_rewriter = QueryRewriterService()
