"""Grounded answer synthesis from final retrieval chunks."""

from __future__ import annotations

import json
from dataclasses import dataclass

import requests

from sovereignlex.config import Settings
from sovereignlex.retrieval.models import RetrievedChunk


@dataclass(slots=True, frozen=True)
class GroundedAnswer:
    """Represent one grounded answer generated from selected chunks."""

    text: str
    model_name: str
    used_chunk_ids: list[str]


class OllamaGroundedAnswerGenerator:
    """Generate grounded answers from selected chunks using local Ollama."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        timeout_seconds: float = 45.0,
        temperature: float = 0.0,
        max_chunk_chars: int = 1200,
    ) -> None:
        """Store runtime options for grounded local answer generation."""

        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._max_chunk_chars = max_chunk_chars

    @classmethod
    def from_settings(cls,
                      settings: Settings) -> OllamaGroundedAnswerGenerator:
        """Build answer generator from application settings."""

        return cls(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_model,
        )

    def _shorten_text(self, text: str) -> str:
        """Cap chunk text length to control prompt size."""

        normalized = " ".join(text.split())
        if len(normalized) <= self._max_chunk_chars:
            return normalized
        return normalized[:self._max_chunk_chars].rstrip() + "..."

    def _is_dsgvo_bdsg_comparison(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> bool:
        """Return True when question/chunks indicate DSGVO and BDSG comparison."""

        query_lower = query.lower()
        mentions_query = "2016/679" in query and "bdsg" in query_lower

        source_names = " ".join(chunk.source.lower() for chunk in chunks)
        mentions_sources = "bdsg" in source_names and "celex_32016r0679" in source_names

        return mentions_query or mentions_sources

    def _build_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Build strict grounded-answer instructions for local generation."""

        evidence = [{
            "chunk_id": chunk.chunk_id,
            "source": chunk.source,
            "page_number": chunk.page_number,
            "text": self._shorten_text(chunk.text),
        } for chunk in chunks]

        if self._is_dsgvo_bdsg_comparison(query=query, chunks=chunks):
            answer_format = ("### Aufgaben nach Verordnung (EU) 2016/679\n"
                             "- ... [chunk_id]\n"
                             "### Ergaenzungen durch BDSG\n"
                             "- ... [chunk_id]\n"
                             "### Quellen\n"
                             "- [chunk_id] source (page X)")
        else:
            answer_format = ("### Antwort\n"
                             "- ... [chunk_id]\n"
                             "### Quellen\n"
                             "- [chunk_id] source (page X)")

        return (
            "Du bist ein juristischer Assistent fuer ein lokales RAG-System. "
            "Nutze ausschliesslich die bereitgestellten Belegstellen. "
            "Wenn eine Information in den Belegstellen fehlt, schreibe: "
            "Nicht in den bereitgestellten Quellen enthalten.\n\n"
            "Regeln:\n"
            "1) Jede inhaltliche Bullet muss mindestens einen chunk_id-Beleg tragen.\n"
            "2) Keine Aussagen ausserhalb der Belegstellen.\n"
            "3) Antwort auf Deutsch.\n"
            "4) Gib nur Markdown aus, ohne zusaetzliche Erklaerung.\n\n"
            f"Format:\n{answer_format}\n\n"
            f"Frage: {json.dumps(query, ensure_ascii=True)}\n"
            f"Belegstellen: {json.dumps(evidence, ensure_ascii=True)}")

    def generate(self, query: str,
                 chunks: list[RetrievedChunk]) -> GroundedAnswer:
        """Generate a grounded answer from selected chunks only."""

        if not chunks:
            raise ValueError(
                "At least one chunk is required for answer generation")

        prompt = self._build_prompt(query=query, chunks=chunks)
        response = requests.post(
            f"{self._base_url}/api/generate",
            json={
                "model": self._model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self._temperature,
                },
            },
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()

        payload = response.json()
        raw_answer = payload.get("response")
        if not isinstance(raw_answer, str) or not raw_answer.strip():
            raise RuntimeError("Ollama returned an empty grounded answer")

        return GroundedAnswer(
            text=raw_answer.strip(),
            model_name=self._model_name,
            used_chunk_ids=[chunk.chunk_id for chunk in chunks],
        )
