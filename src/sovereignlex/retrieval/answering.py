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

    def _is_dsgvo_bdsg_comparison(self, query: str) -> bool:
        """Return True when the question asks about both the GDPR and the BDSG."""

        query_lower = query.lower()
        mentions_gdpr = any(term in query_lower
                            for term in ("2016/679", "dsgvo", "gdpr"))
        return mentions_gdpr and "bdsg" in query_lower

    def _build_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Build strict grounded-answer instructions for local generation."""

        evidence = [{
            "id": index,
            "source": chunk.source,
            "page_number": chunk.page_number,
            "text": self._shorten_text(chunk.text),
        } for index, chunk in enumerate(chunks, start=1)]

        if self._is_dsgvo_bdsg_comparison(query=query):
            answer_format = ("### Aufgaben nach Verordnung (EU) 2016/679\n"
                             "- <Aussage> [1]\n"
                             "### Ergaenzungen durch BDSG\n"
                             "- <Aussage> [2]")
        else:
            answer_format = "### Antwort\n- <Aussage> [1]"

        return (
            "Du bist ein juristischer Assistent fuer ein lokales RAG-System. "
            "Nutze ausschliesslich die bereitgestellten Belegstellen. "
            "Wenn eine Information in den Belegstellen fehlt, schreibe: "
            "Nicht in den bereitgestellten Quellen enthalten.\n\n"
            "Regeln:\n"
            "1) Jede Bullet enthaelt eine inhaltliche Aussage und endet mit der "
            "Nummer ihrer Belegstelle in eckigen Klammern, z. B. [1].\n"
            "2) Keine Aussagen ausserhalb der Belegstellen.\n"
            "3) Antwort auf Deutsch.\n"
            "4) Gib nur die Bullets im Format aus, ohne Quellenliste und ohne "
            "zusaetzliche Erklaerung.\n\n"
            f"Format:\n{answer_format}\n\n"
            f"Frage: {json.dumps(query, ensure_ascii=True)}\n"
            f"Belegstellen: {json.dumps(evidence, ensure_ascii=True)}")

    @staticmethod
    def _format_sources(chunks: list[RetrievedChunk]) -> str:
        """List each evidence number with its file and page."""

        lines = ["### Quellen"]
        for index, chunk in enumerate(chunks, start=1):
            page = (f", Seite {chunk.page_number}"
                    if chunk.page_number is not None else "")
            lines.append(f"- [{index}] {chunk.source}{page}")
        return "\n".join(lines)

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

        body = raw_answer.split("### Quellen")[0].strip()
        return GroundedAnswer(
            text=f"{body}\n\n{self._format_sources(chunks)}",
            model_name=self._model_name,
            used_chunk_ids=[chunk.chunk_id for chunk in chunks],
        )
