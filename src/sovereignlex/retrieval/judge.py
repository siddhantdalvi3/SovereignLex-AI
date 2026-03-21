"""Optional local LLM judge for candidate relevance selection."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Protocol

import requests

from sovereignlex.config import Settings
from sovereignlex.retrieval.models import RetrievedChunk


class ChunkJudge(Protocol):
    """Protocol for optional final-stage LLM chunk selection."""

    def judge(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return the selected chunks in preferred order."""


class OllamaLLMJudge:
    """Use a local Ollama model to choose final chunks from candidates."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        timeout_seconds: float,
        temperature: float,
        max_chunk_chars: int,
    ) -> None:
        """Store runtime settings for local JSON-mode judge calls."""

        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._max_chunk_chars = max_chunk_chars

    @classmethod
    def from_settings(cls, settings: Settings) -> OllamaLLMJudge:
        """Build a judge instance from app settings."""

        model_name = settings.retrieval_llm_judge_model or settings.ollama_model
        return cls(
            base_url=settings.ollama_base_url,
            model_name=model_name,
            timeout_seconds=settings.retrieval_llm_judge_timeout_seconds,
            temperature=settings.retrieval_llm_judge_temperature,
            max_chunk_chars=settings.retrieval_llm_judge_max_chunk_chars,
        )

    def _shorten_text(self, text: str) -> str:
        """Cap candidate text to keep judge prompts small and predictable."""

        normalized = " ".join(text.split())
        if len(normalized) <= self._max_chunk_chars:
            return normalized
        return normalized[:self._max_chunk_chars].rstrip() + "..."

    def _build_prompt(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> str:
        """Create a strict JSON-only relevance-ranking prompt."""

        candidates = []
        for chunk in chunks:
            candidates.append({
                "chunk_id":
                chunk.chunk_id,
                "source":
                chunk.source,
                "page_number":
                chunk.page_number,
                "similarity_score":
                round(chunk.similarity_score, 6),
                "lexical_score": (round(chunk.lexical_score, 6) if
                                  chunk.lexical_score is not None else None),
                "rerank_score": (round(chunk.rerank_score, 6)
                                 if chunk.rerank_score is not None else None),
                "text":
                self._shorten_text(chunk.text),
            })

        candidate_json = json.dumps(candidates, ensure_ascii=True)

        return (
            "You are a legal retrieval relevance judge for a local RAG system. "
            "Rank the most relevant chunks for the user query. "
            "Do not invent data and do not add chunk ids not present in input. "
            "Prefer chunks that include direct legal anchors and explicit answers. "
            "\n\n"
            "Return strict JSON with this schema only: "
            '{"ranked": [{"chunk_id": "string", "score": 0.0, "reason": "string"}]}'
            "\nRules:"
            "\n- score must be between 0.0 and 1.0"
            "\n- include at most top_k items"
            "\n- use unique chunk_id values"
            "\n- no markdown, no commentary"
            f"\n\ntop_k={top_k}"
            f"\nquery={json.dumps(query, ensure_ascii=True)}"
            f"\ncandidates={candidate_json}")

    def _parse_json_object(self, raw_text: str) -> dict[str, Any]:
        """Parse JSON from model output, including wrapped payload fallback."""

        stripped = raw_text.strip()
        if not stripped:
            return {}

        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        first_brace = stripped.find("{")
        last_brace = stripped.rfind("}")
        if first_brace == -1 or last_brace == -1 or first_brace >= last_brace:
            return {}

        candidate = stripped[first_brace:last_brace + 1]
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            return {}

        if isinstance(parsed, dict):
            return parsed
        return {}

    def judge(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Call local Ollama and return model-selected chunk ordering."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not chunks:
            return []

        prompt = self._build_prompt(query=query, chunks=chunks, top_k=top_k)

        response = requests.post(
            f"{self._base_url}/api/generate",
            json={
                "model": self._model_name,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": self._temperature,
                },
            },
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()

        payload = response.json()
        raw_response = payload.get("response")
        if not isinstance(raw_response, str):
            return []

        parsed = self._parse_json_object(raw_response)
        ranked_items = parsed.get("ranked")
        if not isinstance(ranked_items, list):
            return []

        chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        selected: list[RetrievedChunk] = []
        seen: set[str] = set()

        for item in ranked_items:
            if not isinstance(item, dict):
                continue

            chunk_id = item.get("chunk_id")
            if not isinstance(chunk_id, str):
                continue
            if chunk_id in seen:
                continue

            chunk = chunk_by_id.get(chunk_id)
            if chunk is None:
                continue

            raw_score = item.get("score")
            if isinstance(raw_score, (int, float)):
                score = float(raw_score)
            else:
                score = 0.0
            score = max(0.0, min(1.0, score))

            reason_value = item.get("reason")
            reason = reason_value if isinstance(reason_value, str) else None

            selected.append(
                replace(
                    chunk,
                    llm_judge_score=score,
                    llm_judge_reason=reason,
                ))
            seen.add(chunk_id)

            if len(selected) >= top_k:
                break

        return selected
