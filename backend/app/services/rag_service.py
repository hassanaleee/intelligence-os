import logging
import os
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
import unicodedata
from openai import AsyncOpenAI

from app.core.config import settings
from app.core.metrics import LLM_GENERATION_DURATION_SECONDS
from app.core.telemetry import trace_span
from app.llm.base import BaseLLMProvider, LLMGenerationConfig, LLMMessage
from app.llm.factory import get_llm_provider
from app.llm.gemini_provider import GeminiProvider, sanitize_gemini_model_name
from app.llm.ollama_provider import OllamaProvider
from app.rag.guardrails import (
    evaluate_grounded_refusal_guardrail,
    filter_sufficient_candidates,
    is_context_sufficient,
)
from app.services.retrieval_service import SearchResultItem

logger = logging.getLogger(__name__)

CITATION_REGEX = re.compile(r"\[Sources?:?\s*([^\]]+)\]", re.IGNORECASE)

SYSTEM_INSTRUCTION = (
    "You are Intelligence OS, a precise enterprise knowledge assistant. Answer the user's specific question directly and concisely in 1-2 natural sentences using the facts in the provided contexts.\n"
    "- Equivalence: Interpret domain-equivalent terms naturally based on context (e.g., 'session' and 'class', 'portal' and 'system'). Do not invent facts, but do connect equivalent phrasing present in the context.\n"
    "- Citations: Always cite sources inline at the end of statements using [Source X] corresponding to the numbered context blocks (e.g., 'The project code is ZPL-NFS-026 [Source 1].').\n"
    "- Directness: State the answer directly without meta-commentary, apologies, or hedging (do NOT say 'According to the context' or 'The document states'). Just state the factual answer directly.\n"
    "- Single Response: If the facts answer the question, output ONLY the factual answer and citation. NEVER append disclaimers, warnings, or refusal statements if you have answered the question.\n"
    "- Absent Facts: If the requested information is absent, not specified, or cannot be found in the context, reply ONLY with:\n"
    "  'I cannot find sufficient evidence in the organization\\'s documents to answer this question.'"
)


class RAGService:
    """
    Provider-agnostic RAG Generation Service.
    Supports streaming and non-streaming generation across Ollama, vLLM, OpenAI,
    and Gemini behind BaseLLMProvider, plus deterministic grounded fallback.
    """

    @staticmethod
    def sanitize_model_name(model_name: Optional[str]) -> str:
        return sanitize_gemini_model_name(model_name)

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
    ):
        self.api_key = api_key
        self.model = model or settings.LLM_MODEL
        self.gemini_api_key = gemini_api_key or settings.GEMINI_API_KEY
        self.gemini_model = self.sanitize_model_name(gemini_model or settings.GEMINI_MODEL)
        self._explicit_provider = llm_provider
        self._client: Optional[AsyncOpenAI] = None
        self._cached_key: Optional[str] = None

    @property
    def client(self) -> Optional[AsyncOpenAI]:
        current_key = self.api_key or settings.OPENAI_API_KEY
        if current_key and current_key.strip():
            if self._client is None or self._cached_key != current_key:
                try:
                    self._client = AsyncOpenAI(api_key=current_key.strip())
                    self._cached_key = current_key
                except Exception as exc:
                    logger.warning(f"Failed to initialize OpenAI client in RAGService: {exc}")
                    self._client = None
        else:
            self._client = None
        return self._client

    def _active_provider_name(self) -> str:
        if self._explicit_provider is not None:
            return self._explicit_provider.provider_name
        return os.environ.get("LLM_PROVIDER", settings.LLM_PROVIDER).lower()

    def _get_provider(self) -> Optional[BaseLLMProvider]:
        if self._explicit_provider is not None:
            return self._explicit_provider
        provider_name = self._active_provider_name()
        if provider_name == "mock":
            return None
        if provider_name == "gemini":
            key = self.gemini_api_key or settings.GEMINI_API_KEY
            if not key or not key.strip():
                return None
            return GeminiProvider(api_key=key, default_model=self.gemini_model)
        if provider_name == "openai":
            key = self.api_key or settings.OPENAI_API_KEY
            if not key or not key.strip():
                return None
            return get_llm_provider("openai", model=self.model, api_key=key)
        return get_llm_provider(provider_name=provider_name, model=self.model)

    def format_context_block(
        self,
        candidates: List[SearchResultItem],
        max_tokens: int = settings.MAX_CONTEXT_TOKENS,
    ) -> Tuple[str, Dict[int, SearchResultItem]]:
        """Assembles context block strictly formatted with numbered source tags."""
        context_blocks = []
        source_map: Dict[int, SearchResultItem] = {}

        max_chars = max_tokens * 4
        current_chars = 0

        for i, item in enumerate(candidates, start=1):
            page_str = str(item.page_number) if item.page_number is not None else "N/A"
            section_str = item.section_heading if item.section_heading else "General"
            block = (
                f"[Source {i}] (Document: {item.document_title}, Page: {page_str}, Section: {section_str})\n"
                f"{item.content.strip()}"
            )

            if current_chars + len(block) > max_chars and context_blocks:
                logger.info(
                    f"Context reached token budget ({current_chars // 4} tokens). Truncating at {i - 1} sources."
                )
                break

            context_blocks.append(block)
            source_map[i] = item
            current_chars += len(block) + 2

        return "\n\n".join(context_blocks), source_map

    def validate_and_extract_citations(
        self,
        answer: str,
        source_map: Dict[int, SearchResultItem],
    ) -> Tuple[List[Dict[str, Any]], List[int]]:
        """Extracts [Source X] citations and maps each to chunk metadata."""
        mapped_citations: List[Dict[str, Any]] = []
        unmapped_indices: List[int] = []
        seen_indices = set()

        for match in CITATION_REGEX.finditer(answer):
            inner = match.group(1)
            for part in re.split(r"[,;]", inner):
                part = part.strip()
                if re.search(r"\bpage\b", part, re.IGNORECASE):
                    continue
                nums = re.findall(r"\b\d+\b", part)
                for num_str in nums:
                    idx = int(num_str)
                    if idx in seen_indices:
                        continue
                    seen_indices.add(idx)

                    if idx in source_map:
                        chunk = source_map[idx]
                        mapped_citations.append(
                            {
                                "source_index": idx,
                                "source_tag": f"[Source {idx}]",
                                "chunk_id": str(chunk.chunk_id),
                                "document_id": str(chunk.document_id),
                                "document_title": chunk.document_title,
                                "page_number": chunk.page_number,
                                "section_heading": chunk.section_heading,
                                "content_snippet": chunk.content[:200] if chunk.content else "",
                            }
                        )
                    else:
                        unmapped_indices.append(idx)
                        logger.warning(
                            f"Answer hallucinated citation [Source {idx}] not in context."
                        )

        return mapped_citations, unmapped_indices

    def _generate_fallback_answer(
        self,
        query: str,
        source_map: Dict[int, SearchResultItem],
    ) -> Tuple[str, bool]:
        """Deterministic factual answer generator with structured pair extraction."""
        query_lower = query.lower()
        stopwords = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "the", "and", "or", "but", "for", "with", "this", "that", "these", "those",
            "is", "are", "was", "were", "been", "being", "have", "has", "had", "does",
            "did", "doing", "would", "should", "could", "from", "into", "during",
            "before", "after", "above", "below", "to", "of", "in", "on", "at", "by",
            "an", "a", "it", "its", "they", "them", "their", "tell", "me", "about",
        }
        query_words = [
            w for w in re.findall(r"\w+", query_lower)
            if len(w) > 2 and w not in stopwords
        ]

        if not query_words:
            return settings.INSUFFICIENT_EVIDENCE_PHRASE, True

        entity: Optional[str] = None
        m_entity = re.search(r"\bof\s+([A-Za-z0-9_\s]+?)(?:\?|$|\.|\,)", query, re.IGNORECASE)
        if m_entity:
            ent = m_entity.group(1).strip()
            if ent.lower() not in {"this", "that", "the", "it", "them", "these", "those"}:
                entity = ent.title()
        if not entity:
            m_entity = re.search(r"\b([A-Za-z0-9_-]+)\'s\b", query, re.IGNORECASE)
            if m_entity:
                entity = m_entity.group(1).strip().title()

        entity_words = set(re.findall(r"\w+", entity.lower())) if entity else set()
        attr_words = [w for w in query_words if w not in entity_words]

        pair_candidates: List[Tuple[str, str, int, str]] = []
        for idx, item in source_map.items():
            lines = [
                unicodedata.normalize("NFKD", line.strip())
                for line in item.content.splitlines()
                if line.strip()
            ]
            for i, line in enumerate(lines):
                for delim in (":", "|"):
                    if delim in line:
                        k, v = [p.strip() for p in line.split(delim, 1)]
                        if k and v:
                            pair_candidates.append((k, v, idx, "delim"))

                m_role = re.match(
                    r"^(.*(?:Supervisor|Manager|Officer|Chairman|CEO|President|Director|Lead|Head|Workforce|Scale|Hours|Cycle))\s+(.*)$",
                    line,
                    re.IGNORECASE,
                )
                if m_role:
                    k, v = m_role.group(1).strip(), m_role.group(2).strip()
                    if k and v:
                        pair_candidates.append((k, v, idx, "role_table"))

                m_same = re.match(
                    r"^([A-Za-z\s\(\)/&]+?)\s{1,4}(\d+.*|PKR\b.*|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)$",
                    line,
                )
                if m_same:
                    k, v = m_same.group(1).strip(), m_same.group(2).strip()
                    if k and v and len(k.split()) >= 2:
                        pair_candidates.append((k, v, idx, "same_line"))

                if i + 1 < len(lines):
                    next_line = lines[i + 1]
                    if len(line.split()) <= 6 and not line.startswith("#") and not line.startswith("---"):
                        if len(next_line.split()) <= 10 and not next_line.startswith("#"):
                            pair_candidates.append((line, next_line, idx, "multiline"))

        scored_pairs: List[Tuple[float, str, str, int, str]] = []
        for k, v, idx, ctype in pair_candidates:
            k_lower = k.lower()
            v_lower = v.lower()
            combined = f"{k_lower} {v_lower}"

            matches = 0
            attr_matches = 0
            for w in query_words:
                stem = w[:-1] if w.endswith("s") and len(w) > 3 else w
                if w in k_lower or stem in k_lower:
                    matches += 1
                    if w in attr_words or stem in attr_words:
                        attr_matches += 1

            if attr_words and attr_matches == 0:
                continue
            if matches == 0:
                continue

            score = matches * 3.0
            if len(query_words) >= 2:
                for j in range(len(query_words) - 1):
                    pair = f"{query_words[j]} {query_words[j+1]}"
                    if pair in k_lower or pair in combined:
                        score += 3.0

            is_name = bool(re.match(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*$", v))
            if (
                re.search(r"\d+", v)
                or re.search(r"\b(personnel|members|team|categories|cube|hours|scale|pkr)\b", v_lower)
                or is_name
            ):
                score += 4.0

            scored_pairs.append((score, k, v, idx, ctype))

        scored_pairs.sort(key=lambda x: x[0], reverse=True)
        if scored_pairs:
            _, k, v, source_idx, _ = scored_pairs[0]
            clean_key = re.sub(r"^[#*\-\s]+", "", k).strip().lower()
            clean_val = re.sub(r"^[#*\-\s]+", "", v).strip().rstrip(".,; ")
            val_parts = clean_val.split()
            if (
                len(val_parts) >= 2
                and val_parts[0].isdigit()
                and val_parts[1].lower() in {"personnel", "team members", "members", "categories", "employees", "staff"}
            ):
                clean_val_formatted = f"{val_parts[0]} {val_parts[1].lower()}" + (
                    " " + " ".join(val_parts[2:]) if len(val_parts) > 2 else ""
                )
            else:
                clean_val_formatted = clean_val

            if entity and entity.lower() not in clean_key:
                return f"The {clean_key} of {entity} is {clean_val_formatted} [Source {source_idx}].", False
            return f"The {clean_key} is {clean_val_formatted} [Source {source_idx}].", False

        candidate_matches: List[Tuple[float, int, str]] = []
        for idx, item in source_map.items():
            clean_content = re.sub(r"^#+[^\n]*\n*", "", item.content, flags=re.MULTILINE).strip()
            raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", clean_content)
            for sentence in raw_sentences:
                sent_clean = sentence.strip()
                if not sent_clean or len(sent_clean) < 10 or len(sent_clean) > 350:
                    continue
                if sent_clean.startswith("#") or sent_clean.startswith("---"):
                    continue
                sent_lower = sent_clean.lower()

                matched_query_words = 0
                for w in query_words:
                    stem = w[:-1] if w.endswith("s") and len(w) > 3 else w
                    if w in sent_lower or stem in sent_lower:
                        matched_query_words += 1

                subphrase_bonus = 0
                if len(query_words) >= 2:
                    for i in range(len(query_words) - 1):
                        pair = f"{query_words[i]} {query_words[i+1]}"
                        if pair in sent_lower:
                            subphrase_bonus += 2

                score = matched_query_words * 2.0 + subphrase_bonus
                min_required = min(2, len(query_words))
                if matched_query_words >= min_required and score >= 2.0:
                    candidate_matches.append((score, idx, sent_clean))

        if not candidate_matches:
            return settings.INSUFFICIENT_EVIDENCE_PHRASE, True

        candidate_matches.sort(key=lambda x: x[0], reverse=True)
        _, best_idx, best_sentence = candidate_matches[0]
        cleaned_sent = best_sentence.rstrip(".!? ")
        return f"{cleaned_sent} [Source {best_idx}].", False

    def _generate_grounded_mock_answer(
        self,
        query: str,
        source_map: Dict[int, SearchResultItem],
    ) -> Tuple[str, bool]:
        return self._generate_fallback_answer(query, source_map)

    async def _generate_ollama_content(
        self,
        system_instruction: str,
        prompt: str,
    ) -> str:
        provider = OllamaProvider(default_model=self.model)
        resp = await provider.generate(
            [
                LLMMessage(role="system", content=system_instruction),
                LLMMessage(role="user", content=prompt),
            ],
            config=LLMGenerationConfig(
                model=self.model,
                temperature=0.0,
                max_tokens=90,
            ),
        )
        return resp.content

    async def _generate_gemini_content(
        self,
        system_instruction: str,
        prompt: str,
    ) -> str:
        provider = GeminiProvider(
            api_key=self.gemini_api_key or settings.GEMINI_API_KEY,
            default_model=self.gemini_model,
        )
        resp = await provider.generate(
            [
                LLMMessage(role="system", content=system_instruction),
                LLMMessage(role="user", content=prompt),
            ],
        )
        return resp.content

    def _build_trace_data(
        self,
        original_query: str,
        rewritten_query: str,
        candidates: List[SearchResultItem],
        candidate_count: int,
        source_map: Dict[int, SearchResultItem],
        retrieval_latency_ms: float,
        rerank_latency_ms: float,
        gen_latency_ms: float,
        is_refusal: bool,
        provider_name: str,
        model_name: str,
    ) -> Dict[str, Any]:
        total_latency_ms = retrieval_latency_ms + rerank_latency_ms + gen_latency_ms
        return {
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "retrieval_candidate_count": candidate_count,
            "reranked_scores": [
                {
                    "chunk_id": str(c.chunk_id),
                    "document_id": str(c.document_id),
                    "document_title": c.document_title,
                    "score": c.score,
                    "rerank_score": c.rerank_score,
                }
                for c in candidates
            ],
            "selected_sources": [
                {
                    "source_index": idx,
                    "chunk_id": str(c.chunk_id),
                    "document_id": str(c.document_id),
                    "document_title": c.document_title,
                    "page_number": c.page_number,
                    "section_heading": c.section_heading,
                }
                for idx, c in source_map.items()
            ],
            "latency_ms": {
                "retrieval": round(retrieval_latency_ms, 2),
                "rerank": round(rerank_latency_ms, 2),
                "generation": round(gen_latency_ms, 2),
                "total": round(total_latency_ms, 2),
            },
            "generation_latency_ms": round(gen_latency_ms, 2),
            "is_refusal": is_refusal,
            "llm_provider": provider_name,
            "llm_model": model_name,
        }

    def _finalize_answer_and_citations(
        self,
        raw_answer: str,
        source_map: Dict[int, SearchResultItem],
    ) -> Tuple[str, List[Dict[str, Any]], bool]:
        answer, is_refusal = evaluate_grounded_refusal_guardrail(
            raw_answer, is_sufficient=True
        )
        citations: List[Dict[str, Any]] = []
        if not is_refusal:
            citations, _ = self.validate_and_extract_citations(answer, source_map)
            if not citations and source_map:
                primary_idx = next(iter(source_map.keys()))
                answer = f"{answer.rstrip('. ')} [Source {primary_idx}]."
                citations, _ = self.validate_and_extract_citations(answer, source_map)
        return answer, citations, is_refusal

    async def generate_rag_response(
        self,
        original_query: str,
        rewritten_query: str,
        candidates: List[SearchResultItem],
        retrieval_candidate_count: Optional[int] = None,
        retrieval_latency_ms: float = 0.0,
        rerank_latency_ms: float = 0.0,
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes the end-to-end grounded RAG synthesis pipeline."""
        t_gen_start = time.perf_counter()
        candidate_count = (
            retrieval_candidate_count
            if retrieval_candidate_count is not None
            else len(candidates)
        )
        provider_name = self._active_provider_name()
        active_model = model_override or self.model

        threshold = getattr(settings, "GUARDRAIL_SCORE_THRESHOLD", 0.45)
        if not candidates or not is_context_sufficient(candidates, threshold=threshold):
            gen_latency_ms = (time.perf_counter() - t_gen_start) * 1000.0
            trace_data = self._build_trace_data(
                original_query=original_query,
                rewritten_query=rewritten_query,
                candidates=candidates,
                candidate_count=candidate_count,
                source_map={},
                retrieval_latency_ms=retrieval_latency_ms,
                rerank_latency_ms=rerank_latency_ms,
                gen_latency_ms=gen_latency_ms,
                is_refusal=True,
                provider_name=provider_name,
                model_name=active_model,
            )
            return {
                "answer": settings.INSUFFICIENT_EVIDENCE_PHRASE,
                "citations": [],
                "trace_data": trace_data,
            }

        filtered_candidates = filter_sufficient_candidates(
            candidates,
            threshold=threshold,
            min_candidates=3,
            max_candidates=5,
        )
        context_str, source_map = self.format_context_block(filtered_candidates)

        answer = ""
        provider = self._get_provider()

        with trace_span("rag.generate", {"provider": provider_name, "model": active_model}):
            if provider is not None:
                user_prompt = (
                    f"Context:\n{context_str}\n\n"
                    f"Question: {rewritten_query}\n\n"
                    "Concise Answer:"
                )
                messages = [
                    LLMMessage(role="system", content=SYSTEM_INSTRUCTION),
                    LLMMessage(role="user", content=user_prompt),
                ]
                cfg = LLMGenerationConfig(
                    model=active_model if provider_name != "gemini" else self.gemini_model,
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=90 if provider_name in ("ollama", "local") else settings.LLM_MAX_TOKENS,
                    timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
                )
                try:
                    resp = await provider.generate(messages, config=cfg)
                    answer = resp.content.strip()
                    active_model = resp.model
                    LLM_GENERATION_DURATION_SECONDS.labels(
                        provider=provider.provider_name, model=active_model, status="success"
                    ).observe((time.perf_counter() - t_gen_start))
                except Exception as exc:
                    LLM_GENERATION_DURATION_SECONDS.labels(
                        provider=provider.provider_name, model=active_model, status="error"
                    ).observe((time.perf_counter() - t_gen_start))
                    if provider_name in ("ollama", "local", "vllm"):
                        logger.error(f"LLM generation failed for {provider_name}: {exc}")
                        raise RuntimeError(f"Local {provider_name} LLM generation failed: {exc}") from exc
                    logger.warning(f"{provider_name} generation failed ({exc}); using deterministic fallback.")
                    answer = ""

            if not answer:
                answer, _ = self._generate_fallback_answer(
                    query=rewritten_query,
                    source_map=source_map,
                )

        final_answer, citations, is_refusal = self._finalize_answer_and_citations(
            answer, source_map
        )
        gen_latency_ms = (time.perf_counter() - t_gen_start) * 1000.0
        trace_data = self._build_trace_data(
            original_query=original_query,
            rewritten_query=rewritten_query,
            candidates=candidates,
            candidate_count=candidate_count,
            source_map=source_map,
            retrieval_latency_ms=retrieval_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            gen_latency_ms=gen_latency_ms,
            is_refusal=is_refusal,
            provider_name=provider_name,
            model_name=active_model,
        )

        return {
            "answer": final_answer,
            "citations": citations,
            "trace_data": trace_data,
        }

    async def stream_rag_response(
        self,
        original_query: str,
        rewritten_query: str,
        candidates: List[SearchResultItem],
        retrieval_candidate_count: Optional[int] = None,
        retrieval_latency_ms: float = 0.0,
        rerank_latency_ms: float = 0.0,
        model_override: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Streams incremental tokens from the configured LLM provider and emits a
        final payload containing verified citations and telemetry trace_data.
        """
        t_gen_start = time.perf_counter()
        candidate_count = (
            retrieval_candidate_count
            if retrieval_candidate_count is not None
            else len(candidates)
        )
        provider_name = self._active_provider_name()
        active_model = model_override or self.model

        threshold = getattr(settings, "GUARDRAIL_SCORE_THRESHOLD", 0.45)
        if not candidates or not is_context_sufficient(candidates, threshold=threshold):
            gen_latency_ms = (time.perf_counter() - t_gen_start) * 1000.0
            yield {"type": "token", "delta": settings.INSUFFICIENT_EVIDENCE_PHRASE}
            yield {
                "type": "final",
                "answer": settings.INSUFFICIENT_EVIDENCE_PHRASE,
                "citations": [],
                "trace_data": self._build_trace_data(
                    original_query=original_query,
                    rewritten_query=rewritten_query,
                    candidates=candidates,
                    candidate_count=candidate_count,
                    source_map={},
                    retrieval_latency_ms=retrieval_latency_ms,
                    rerank_latency_ms=rerank_latency_ms,
                    gen_latency_ms=gen_latency_ms,
                    is_refusal=True,
                    provider_name=provider_name,
                    model_name=active_model,
                ),
            }
            return

        filtered_candidates = filter_sufficient_candidates(
            candidates,
            threshold=threshold,
            min_candidates=3,
            max_candidates=5,
        )
        context_str, source_map = self.format_context_block(filtered_candidates)
        provider = self._get_provider()

        chunks: List[str] = []
        if provider is not None and settings.LLM_STREAMING_ENABLED:
            user_prompt = (
                f"Context:\n{context_str}\n\n"
                f"Question: {rewritten_query}\n\n"
                "Concise Answer:"
            )
            messages = [
                LLMMessage(role="system", content=SYSTEM_INSTRUCTION),
                LLMMessage(role="user", content=user_prompt),
            ]
            cfg = LLMGenerationConfig(
                model=active_model if provider_name != "gemini" else self.gemini_model,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=90 if provider_name in ("ollama", "local") else settings.LLM_MAX_TOKENS,
                timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
            )
            try:
                async for chunk in provider.stream(messages, config=cfg):
                    if chunk.delta:
                        chunks.append(chunk.delta)
                        yield {"type": "token", "delta": chunk.delta}
            except Exception as exc:
                if provider_name in ("ollama", "local", "vllm"):
                    raise RuntimeError(f"Local {provider_name} streaming failed: {exc}") from exc
                logger.warning(f"Streaming failed ({exc}); using fallback.")
                chunks = []

        raw_answer = "".join(chunks).strip()
        if not raw_answer:
            raw_answer, _ = self._generate_fallback_answer(rewritten_query, source_map)
            yield {"type": "token", "delta": raw_answer}

        final_answer, citations, is_refusal = self._finalize_answer_and_citations(
            raw_answer, source_map
        )
        gen_latency_ms = (time.perf_counter() - t_gen_start) * 1000.0
        yield {
            "type": "final",
            "answer": final_answer,
            "citations": citations,
            "trace_data": self._build_trace_data(
                original_query=original_query,
                rewritten_query=rewritten_query,
                candidates=candidates,
                candidate_count=candidate_count,
                source_map=source_map,
                retrieval_latency_ms=retrieval_latency_ms,
                rerank_latency_ms=rerank_latency_ms,
                gen_latency_ms=gen_latency_ms,
                is_refusal=is_refusal,
                provider_name=provider_name,
                model_name=active_model,
            ),
        }


# Global singleton RAG service
rag_service = RAGService()
