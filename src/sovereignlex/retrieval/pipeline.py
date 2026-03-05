"""Retrieval pipeline with optional lexical and LLM-judge stages."""

from __future__ import annotations

from collections.abc import Sequence

from sovereignlex.config import Settings, get_settings
from sovereignlex.retrieval.judge import ChunkJudge, OllamaLLMJudge
from sovereignlex.retrieval.lexical import apply_lexical_scores, select_top_lexical
from sovereignlex.retrieval.models import RetrievalResult, RetrievedChunk
from sovereignlex.retrieval.reranker import CrossEncoderReranker, Reranker
from sovereignlex.retrieval.similarity import similarity_search


def _dedupe_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Return chunks with stable order and unique chunk IDs."""

    deduped: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            continue
        deduped.append(chunk)
        seen_ids.add(chunk.chunk_id)
    return deduped


def _fill_with_fallback(
    primary_chunks: list[RetrievedChunk],
    fallback_chunks: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """Fill missing slots in primary output with fallback chunks."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    merged = _dedupe_chunks(primary_chunks + fallback_chunks)
    return merged[:top_k]


def _normalize_sources(source_filters: Sequence[str] | None) -> list[str]:
    """Return ordered and deduplicated source filters."""

    if source_filters is None:
        return []

    normalized: list[str] = []
    seen: set[str] = set()
    for source in source_filters:
        stripped = source.strip()
        if not stripped or stripped in seen:
            continue
        normalized.append(stripped)
        seen.add(stripped)
    return normalized


def _apply_source_balance(
    primary_chunks: list[RetrievedChunk],
    fallback_chunks: list[RetrievedChunk],
    source_filters: Sequence[str] | None,
    top_k: int,
) -> list[RetrievedChunk]:
    """Ensure final selection includes selected sources when possible."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    merged = _dedupe_chunks(primary_chunks + fallback_chunks)
    if not merged:
        return []

    selected_sources = _normalize_sources(source_filters)
    if len(selected_sources) < 2:
        return merged[:top_k]

    first_by_source: dict[str, RetrievedChunk] = {}
    for chunk in merged:
        if chunk.source in selected_sources and chunk.source not in first_by_source:
            first_by_source[chunk.source] = chunk

    available_sources = [
        source for source in selected_sources if source in first_by_source
    ]
    if not available_sources:
        return merged[:top_k]

    balanced: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for source in available_sources:
        chunk = first_by_source[source]
        if chunk.chunk_id in seen_ids:
            continue
        balanced.append(chunk)
        seen_ids.add(chunk.chunk_id)
        if len(balanced) >= top_k:
            return balanced[:top_k]

    for chunk in merged:
        if chunk.chunk_id in seen_ids:
            continue
        balanced.append(chunk)
        seen_ids.add(chunk.chunk_id)
        if len(balanced) >= top_k:
            break

    return balanced[:top_k]


def retrieve_two_stage(
    query: str,
    settings: Settings | None = None,
    similarity_top_k: int | None = None,
    lexical_top_k: int | None = None,
    rerank_top_k: int | None = None,
    enforce_source_balance: bool | None = None,
    enable_llm_judge: bool | None = None,
    judge_top_k: int | None = None,
    source_filters: list[str] | None = None,
    reranker: Reranker | None = None,
    chunk_judge: ChunkJudge | None = None,
) -> RetrievalResult:
    """Run retrieval stages with optional lexical and LLM-judge refinement."""

    runtime_settings = settings or get_settings()

    resolved_similarity_top_k = (runtime_settings.retrieval_similarity_top_k
                                 if similarity_top_k is None else
                                 similarity_top_k)
    resolved_lexical_top_k = (runtime_settings.retrieval_lexical_top_k
                              if lexical_top_k is None else lexical_top_k)
    resolved_rerank_top_k = (runtime_settings.retrieval_rerank_top_k
                             if rerank_top_k is None else rerank_top_k)
    resolved_judge_top_k = (runtime_settings.retrieval_llm_judge_top_k
                            if judge_top_k is None else judge_top_k)
    use_source_balance = (runtime_settings.retrieval_enforce_source_balance
                          if enforce_source_balance is None else
                          enforce_source_balance)
    use_llm_judge = (runtime_settings.retrieval_enable_llm_judge
                     if enable_llm_judge is None else enable_llm_judge)

    if resolved_similarity_top_k <= 0:
        raise ValueError("similarity_top_k must be greater than 0")
    if resolved_lexical_top_k <= 0:
        raise ValueError("lexical_top_k must be greater than 0")
    if resolved_rerank_top_k <= 0:
        raise ValueError("rerank_top_k must be greater than 0")
    if resolved_judge_top_k <= 0:
        raise ValueError("judge_top_k must be greater than 0")

    candidates = similarity_search(
        query=query,
        settings=runtime_settings,
        top_k=resolved_similarity_top_k,
        source_filters=source_filters,
    )
    lexical_scored_candidates = apply_lexical_scores(query=query,
                                                     chunks=candidates)

    lexical_candidates = (select_top_lexical(
        chunks=lexical_scored_candidates,
        top_k=min(resolved_lexical_top_k, len(lexical_scored_candidates)),
    ) if lexical_scored_candidates else [])

    active_reranker = (reranker
                       if reranker is not None else CrossEncoderReranker(
                           runtime_settings.cross_encoder_model_name))
    selected_chunks = active_reranker.rerank(
        query=query,
        chunks=lexical_scored_candidates,
        top_k=min(resolved_rerank_top_k, len(lexical_scored_candidates)),
    )

    llm_judged_chunks: list[RetrievedChunk] = []
    llm_judge_applied = False

    if use_llm_judge and selected_chunks:
        judge_candidates = _dedupe_chunks(selected_chunks + lexical_candidates)
        judge_limit = min(resolved_judge_top_k, len(judge_candidates))

        if judge_limit > 0:
            active_chunk_judge = (
                chunk_judge if chunk_judge is not None else
                OllamaLLMJudge.from_settings(runtime_settings))

            try:
                judged = active_chunk_judge.judge(
                    query=query,
                    chunks=judge_candidates,
                    top_k=judge_limit,
                )
            except Exception:
                judged = []

            if judged:
                llm_judged_chunks = _fill_with_fallback(
                    primary_chunks=judged,
                    fallback_chunks=selected_chunks,
                    top_k=judge_limit,
                )
                llm_judged_chunks = _fill_with_fallback(
                    primary_chunks=llm_judged_chunks,
                    fallback_chunks=lexical_candidates,
                    top_k=judge_limit,
                )
                llm_judge_applied = True

    final_limit = resolved_judge_top_k if llm_judge_applied else resolved_rerank_top_k
    primary_final_chunks = llm_judged_chunks if llm_judge_applied else selected_chunks
    fallback_final_chunks = _dedupe_chunks(selected_chunks +
                                           lexical_candidates +
                                           lexical_scored_candidates)
    source_balance_requested = use_source_balance and (len(
        _normalize_sources(source_filters)) > 1)
    merged_final_pool = _dedupe_chunks(primary_final_chunks +
                                       fallback_final_chunks)
    final_limit = min(final_limit, len(merged_final_pool))

    if final_limit == 0:
        final_chunks_selected: list[RetrievedChunk] = []
    elif use_source_balance:
        final_chunks_selected = _apply_source_balance(
            primary_chunks=primary_final_chunks,
            fallback_chunks=fallback_final_chunks,
            source_filters=source_filters,
            top_k=final_limit,
        )
    else:
        final_chunks_selected = _fill_with_fallback(
            primary_chunks=primary_final_chunks,
            fallback_chunks=fallback_final_chunks,
            top_k=final_limit,
        )

    final_sources = {chunk.source for chunk in final_chunks_selected}
    source_balance_applied = source_balance_requested and len(
        final_sources) > 1

    return RetrievalResult(
        query=query,
        similarity_candidates=lexical_scored_candidates,
        reranked_chunks=selected_chunks,
        lexical_candidates=lexical_candidates,
        llm_judged_chunks=llm_judged_chunks,
        final_chunks_selected=final_chunks_selected,
        llm_judge_enabled=use_llm_judge,
        llm_judge_applied=llm_judge_applied,
        source_balance_enabled=use_source_balance,
        source_balance_applied=source_balance_applied,
    )
