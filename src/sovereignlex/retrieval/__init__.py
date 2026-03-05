"""Phase 3 retrieval package."""

from sovereignlex.retrieval.answering import (
    GroundedAnswer,
    OllamaGroundedAnswerGenerator,
)
from sovereignlex.retrieval.judge import ChunkJudge, OllamaLLMJudge
from sovereignlex.retrieval.lexical import apply_lexical_scores, select_top_lexical
from sovereignlex.retrieval.models import RetrievalResult, RetrievedChunk
from sovereignlex.retrieval.pipeline import retrieve_two_stage
from sovereignlex.retrieval.reranker import CrossEncoderReranker, Reranker
from sovereignlex.retrieval.similarity import list_available_sources, similarity_search

__all__ = [
    "RetrievedChunk",
    "RetrievalResult",
    "GroundedAnswer",
    "OllamaGroundedAnswerGenerator",
    "similarity_search",
    "list_available_sources",
    "apply_lexical_scores",
    "select_top_lexical",
    "CrossEncoderReranker",
    "Reranker",
    "ChunkJudge",
    "OllamaLLMJudge",
    "retrieve_two_stage",
]
