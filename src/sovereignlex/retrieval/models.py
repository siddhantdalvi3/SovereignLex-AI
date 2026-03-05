"""Data structures for Phase 3 retrieval outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class RetrievedChunk:
    """Represent one retrieved chunk with citation-ready metadata."""

    chunk_id: str
    text: str
    source: str
    page_number: int | None
    source_path: str | None
    similarity_score: float
    rerank_score: float | None = None
    lexical_score: float | None = None
    llm_judge_score: float | None = None
    llm_judge_reason: str | None = None
    metadata: dict[str, Any] | None = None

    @property
    def final_score(self) -> float:
        """Return final score with LLM, rerank, lexical, then similarity fallback."""

        if self.llm_judge_score is not None:
            return self.llm_judge_score
        if self.rerank_score is not None:
            return self.rerank_score
        if self.lexical_score is not None:
            return self.lexical_score
        return self.similarity_score


@dataclass(slots=True, frozen=True)
class RetrievalResult:
    """Contain candidates from stage 1 and selected chunks from stage 2."""

    query: str
    similarity_candidates: list[RetrievedChunk]
    reranked_chunks: list[RetrievedChunk]
    lexical_candidates: list[RetrievedChunk] = field(default_factory=list)
    llm_judged_chunks: list[RetrievedChunk] = field(default_factory=list)
    final_chunks_selected: list[RetrievedChunk] = field(default_factory=list)
    llm_judge_enabled: bool = False
    llm_judge_applied: bool = False
    source_balance_enabled: bool = False
    source_balance_applied: bool = False

    @property
    def final_chunks(self) -> list[RetrievedChunk]:
        """Return the final selection used downstream for answer generation."""

        if self.final_chunks_selected:
            return self.final_chunks_selected
        if self.llm_judged_chunks:
            return self.llm_judged_chunks
        return self.reranked_chunks
