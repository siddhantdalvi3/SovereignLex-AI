"""Tests for Phase 3 retrieval and reranking components."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from sovereignlex.config import Settings
from sovereignlex.retrieval.models import RetrievedChunk
from sovereignlex.retrieval.pipeline import retrieve_two_stage
from sovereignlex.retrieval.similarity import parse_scored_point


class FakePoint:
    """Minimal point object that mimics Qdrant scored points."""

    def __init__(self, point_id: str, score: float,
                 payload: dict[str, object]) -> None:
        """Store test values for parsing assertions."""

        self.id = point_id
        self.score = score
        self.payload = payload


class FakeReranker:
    """Deterministic reranker used for unit testing."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return reranked chunks with synthetic rerank scores."""

        _ = query
        rescored = [
            replace(chunk, rerank_score=chunk.similarity_score + 1.0)
            for chunk in chunks
        ]
        return rescored[:top_k]


class FakeChunkJudge:
    """Deterministic chunk judge used for Stage 3 unit testing."""

    def judge(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return one judged chunk so pipeline fallback filling can be tested."""

        _ = query
        if not chunks:
            return []

        return [
            replace(
                chunks[-1],
                llm_judge_score=0.93,
                llm_judge_reason="contains direct legal anchor",
            )
        ][:top_k]


class FailingChunkJudge:
    """Judge stub that simulates a runtime failure."""

    def judge(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Raise a deterministic exception to verify stage fallback."""

        _ = (query, chunks, top_k)
        raise RuntimeError("judge unavailable")


def test_parse_scored_point_extracts_text_and_metadata() -> None:
    """Parser should extract source, page_number, and text correctly."""

    payload = {
        "source":
        "gdpr.pdf",
        "source_path":
        "/tmp/gdpr.pdf",
        "page_number":
        4,
        "_node_content":
        json.dumps({
            "text": "Article 5 GDPR defines data processing principles.",
            "metadata": {
                "source": "gdpr.pdf",
                "source_path": "/tmp/gdpr.pdf",
                "page_number": 4,
            },
        }),
    }
    point = FakePoint(point_id="chunk-1", score=0.91, payload=payload)

    chunk = parse_scored_point(point)

    assert chunk.chunk_id == "chunk-1"
    assert chunk.source == "gdpr.pdf"
    assert chunk.page_number == 4
    assert chunk.source_path == "/tmp/gdpr.pdf"
    assert "Article 5 GDPR" in chunk.text


def test_parse_scored_point_falls_back_to_node_metadata() -> None:
    """Parser should fallback to node metadata when top-level metadata is absent."""

    payload = {
        "_node_content":
        json.dumps({
            "text": "High-risk systems require conformity checks.",
            "metadata": {
                "source": "ai_act.pdf",
                "source_path": "/tmp/ai_act.pdf",
                "page_number": "12",
            },
        })
    }
    point = FakePoint(point_id="chunk-2", score=0.82, payload=payload)

    chunk = parse_scored_point(point)

    assert chunk.source == "ai_act.pdf"
    assert chunk.page_number == 12
    assert chunk.source_path == "/tmp/ai_act.pdf"


def test_retrieve_two_stage_runs_similarity_and_rerank(
        monkeypatch: object) -> None:
    """Two-stage retrieval should return top-k similarity then top-k reranked."""

    settings = Settings(
        _env_file=None,
        retrieval_similarity_top_k=4,
        retrieval_rerank_top_k=2,
    )

    candidates = [
        RetrievedChunk(
            chunk_id=f"chunk-{index}",
            text=f"Chunk text {index}",
            source="gdpr.pdf",
            page_number=index,
            source_path="/tmp/gdpr.pdf",
            similarity_score=0.9 - (index * 0.1),
        ) for index in range(4)
    ]

    monkeypatch.setattr(
        "sovereignlex.retrieval.pipeline.similarity_search",
        lambda query, settings, top_k, source_filters=None: candidates[:top_k],
    )

    result = retrieve_two_stage(
        query="What are legal bases for processing?",
        settings=settings,
        reranker=FakeReranker(),
    )

    assert len(result.similarity_candidates) == 4
    assert len(result.lexical_candidates) == 4
    assert len(result.reranked_chunks) == 2
    assert all(chunk.rerank_score is not None
               for chunk in result.reranked_chunks)
    assert all(chunk.lexical_score is not None
               for chunk in result.similarity_candidates)


def test_retrieve_two_stage_passes_source_filters(monkeypatch: object) -> None:
    """Two-stage retrieval should pass selected source filters to similarity stage."""

    settings = Settings(
        _env_file=None,
        retrieval_similarity_top_k=3,
        retrieval_rerank_top_k=1,
    )
    captured_filters: list[str] | None = None

    def fake_similarity(
        query: str,
        settings: Settings,
        top_k: int,
        source_filters: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Capture source filters and return one deterministic candidate."""

        nonlocal captured_filters
        _ = (query, settings, top_k)
        captured_filters = source_filters

        return [
            RetrievedChunk(
                chunk_id="chunk-1",
                text="Article 23 tasks and responsibilities.",
                source="englisch_bdsg.pdf",
                page_number=10,
                source_path="/tmp/englisch_bdsg.pdf",
                similarity_score=0.88,
            )
        ]

    monkeypatch.setattr(
        "sovereignlex.retrieval.pipeline.similarity_search",
        fake_similarity,
    )

    result = retrieve_two_stage(
        query="What tasks are listed in Regulation (EU)?",
        settings=settings,
        source_filters=["englisch_bdsg.pdf"],
        reranker=FakeReranker(),
    )

    assert captured_filters == ["englisch_bdsg.pdf"]
    assert len(result.similarity_candidates) == 1
    assert len(result.reranked_chunks) == 1


def test_retrieve_two_stage_balances_final_sources(
        monkeypatch: object) -> None:
    """Final selection should include selected sources when available."""

    settings = Settings(
        _env_file=None,
        retrieval_similarity_top_k=3,
        retrieval_rerank_top_k=2,
        retrieval_enforce_source_balance=True,
    )

    candidates = [
        RetrievedChunk(
            chunk_id="chunk-a1",
            text="BDSG task chunk one",
            source="BDSG.pdf",
            page_number=12,
            source_path="/tmp/bdsg.pdf",
            similarity_score=0.93,
        ),
        RetrievedChunk(
            chunk_id="chunk-a2",
            text="BDSG task chunk two",
            source="BDSG.pdf",
            page_number=24,
            source_path="/tmp/bdsg.pdf",
            similarity_score=0.91,
        ),
        RetrievedChunk(
            chunk_id="chunk-b1",
            text="DSGVO Article 57 task chunk",
            source="CELEX_32016R0679_DE_TXT.pdf",
            page_number=67,
            source_path="/tmp/celex.pdf",
            similarity_score=0.88,
        ),
    ]

    monkeypatch.setattr(
        "sovereignlex.retrieval.pipeline.similarity_search",
        lambda query, settings, top_k, source_filters=None: candidates[:top_k],
    )

    result = retrieve_two_stage(
        query="Vergleiche Aufgaben nach DSGVO und BDSG",
        settings=settings,
        source_filters=["BDSG.pdf", "CELEX_32016R0679_DE_TXT.pdf"],
        reranker=FakeReranker(),
    )

    assert len(result.reranked_chunks) == 2
    assert result.reranked_chunks[0].source == "BDSG.pdf"
    assert result.reranked_chunks[1].source == "BDSG.pdf"

    final_sources = [chunk.source for chunk in result.final_chunks]
    assert "BDSG.pdf" in final_sources
    assert "CELEX_32016R0679_DE_TXT.pdf" in final_sources
    assert result.source_balance_applied is True


def test_retrieve_two_stage_source_balance_low_top_k(
        monkeypatch: object) -> None:
    """Source-balance should degrade gracefully when Top-K is too low."""

    settings = Settings(
        _env_file=None,
        retrieval_similarity_top_k=3,
        retrieval_rerank_top_k=1,
        retrieval_enforce_source_balance=True,
    )

    candidates = [
        RetrievedChunk(
            chunk_id="chunk-a1",
            text="BDSG task chunk one",
            source="BDSG.pdf",
            page_number=12,
            source_path="/tmp/bdsg.pdf",
            similarity_score=0.93,
        ),
        RetrievedChunk(
            chunk_id="chunk-b1",
            text="DSGVO Article 57 task chunk",
            source="CELEX_32016R0679_DE_TXT.pdf",
            page_number=67,
            source_path="/tmp/celex.pdf",
            similarity_score=0.88,
        ),
        RetrievedChunk(
            chunk_id="chunk-a2",
            text="BDSG task chunk two",
            source="BDSG.pdf",
            page_number=24,
            source_path="/tmp/bdsg.pdf",
            similarity_score=0.87,
        ),
    ]

    monkeypatch.setattr(
        "sovereignlex.retrieval.pipeline.similarity_search",
        lambda query, settings, top_k, source_filters=None: candidates[:top_k],
    )

    result = retrieve_two_stage(
        query="Vergleiche Aufgaben nach DSGVO und BDSG",
        settings=settings,
        source_filters=["BDSG.pdf", "CELEX_32016R0679_DE_TXT.pdf"],
        reranker=FakeReranker(),
    )

    assert len(result.final_chunks) == 1
    assert result.final_chunks[0].source == "BDSG.pdf"
    assert result.source_balance_enabled is True
    assert result.source_balance_applied is False


def test_retrieve_two_stage_validates_top_k() -> None:
    """Two-stage retrieval should reject invalid top-k values."""

    settings = Settings(_env_file=None)

    with pytest.raises(ValueError):
        retrieve_two_stage(
            query="test",
            settings=settings,
            similarity_top_k=0,
            reranker=FakeReranker(),
        )

    with pytest.raises(ValueError):
        retrieve_two_stage(
            query="test",
            settings=settings,
            rerank_top_k=0,
            reranker=FakeReranker(),
        )


def test_retrieve_two_stage_applies_llm_judge(monkeypatch: object) -> None:
    """Pipeline should apply Stage 3 judge and expose final chunk selection."""

    settings = Settings(
        _env_file=None,
        retrieval_similarity_top_k=4,
        retrieval_rerank_top_k=2,
        retrieval_llm_judge_top_k=2,
    )

    candidates = [
        RetrievedChunk(
            chunk_id=f"chunk-{index}",
            text=f"Article 57 legal task chunk {index}",
            source="celex.pdf",
            page_number=index,
            source_path="/tmp/celex.pdf",
            similarity_score=0.9 - (index * 0.1),
        ) for index in range(4)
    ]

    monkeypatch.setattr(
        "sovereignlex.retrieval.pipeline.similarity_search",
        lambda query, settings, top_k, source_filters=None: candidates[:top_k],
    )

    result = retrieve_two_stage(
        query="Which tasks are listed in Article 57?",
        settings=settings,
        enable_llm_judge=True,
        chunk_judge=FakeChunkJudge(),
        reranker=FakeReranker(),
    )

    assert result.llm_judge_enabled is True
    assert result.llm_judge_applied is True
    assert len(result.llm_judged_chunks) == 2
    assert result.final_chunks == result.llm_judged_chunks
    assert result.final_chunks[0].llm_judge_score == 0.93


def test_retrieve_two_stage_llm_judge_fallback(monkeypatch: object) -> None:
    """Pipeline should fallback to Stage 2 when judge execution fails."""

    settings = Settings(
        _env_file=None,
        retrieval_similarity_top_k=3,
        retrieval_rerank_top_k=2,
        retrieval_llm_judge_top_k=2,
    )

    candidates = [
        RetrievedChunk(
            chunk_id=f"chunk-{index}",
            text=f"Legal chunk {index}",
            source="gdpr.pdf",
            page_number=index,
            source_path="/tmp/gdpr.pdf",
            similarity_score=0.8 - (index * 0.1),
        ) for index in range(3)
    ]

    monkeypatch.setattr(
        "sovereignlex.retrieval.pipeline.similarity_search",
        lambda query, settings, top_k, source_filters=None: candidates[:top_k],
    )

    result = retrieve_two_stage(
        query="test",
        settings=settings,
        enable_llm_judge=True,
        chunk_judge=FailingChunkJudge(),
        reranker=FakeReranker(),
    )

    assert result.llm_judge_enabled is True
    assert result.llm_judge_applied is False
    assert result.llm_judged_chunks == []
    assert result.final_chunks == result.reranked_chunks
