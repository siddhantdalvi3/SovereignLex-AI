"""Cross-encoder reranking for staged retrieval."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Protocol

from sovereignlex.retrieval.models import RetrievedChunk


class Reranker(Protocol):
    """Protocol for interchangeable chunk rerankers."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return reranked chunks ordered by relevance."""


class CrossEncoderReranker:
    """Rerank candidate chunks using a sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str) -> None:
        """Load the configured cross-encoder model."""

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "sentence-transformers is required for cross-encoder reranking."
            ) from exc

        self._model: Any = CrossEncoder(model_name, max_length=512)
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        """Return the loaded cross-encoder model name."""

        return self._model_name

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score and return top reranked chunks for the given query."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not chunks:
            return []

        pairs = [(query, chunk.text) for chunk in chunks]
        raw_scores = self._model.predict(pairs)

        rescored_chunks: list[RetrievedChunk] = []
        for chunk, raw_score in zip(chunks, raw_scores, strict=True):
            if isinstance(raw_score, (list, tuple)):
                score = float(raw_score[-1])
            else:
                score = float(raw_score)
            rescored_chunks.append(replace(chunk, rerank_score=score))

        rescored_chunks.sort(
            key=lambda chunk: (chunk.rerank_score
                               if chunk.rerank_score is not None else -1.0),
            reverse=True,
        )
        return rescored_chunks[:top_k]
