"""Streamlit entrypoint for service checks and Phase 3 retrieval workbench."""

from __future__ import annotations

import requests
import streamlit as st

from sovereignlex.config import Settings, get_settings
from sovereignlex.qdrant_setup import ensure_qdrant_collection
from sovereignlex.retrieval.answering import (
    GroundedAnswer,
    OllamaGroundedAnswerGenerator,
)
from sovereignlex.retrieval.models import RetrievalResult, RetrievedChunk
from sovereignlex.retrieval.pipeline import retrieve_two_stage
from sovereignlex.retrieval.reranker import CrossEncoderReranker
from sovereignlex.retrieval.similarity import list_available_sources


def check_qdrant_health(
    settings: Settings,
    timeout_seconds: float = 2.0,
) -> tuple[bool, str]:
    """Check whether local Qdrant is reachable and healthy."""

    health_url = f"{settings.qdrant_url}/healthz"
    try:
        response = requests.get(health_url, timeout=timeout_seconds)
        if response.ok:
            return True, "Qdrant API is reachable."
        return False, f"Qdrant returned status code {response.status_code}."
    except requests.RequestException as exc:
        return False, f"Qdrant connection failed: {exc}"


def check_ollama_health(
    settings: Settings,
    timeout_seconds: float = 2.0,
) -> tuple[bool, str]:
    """Check whether local Ollama runtime is reachable."""

    try:
        response = requests.get(settings.ollama_tags_url,
                                timeout=timeout_seconds)
        if response.ok:
            return True, "Ollama API is reachable."
        return False, f"Ollama returned status code {response.status_code}."
    except requests.RequestException as exc:
        return False, f"Ollama connection failed: {exc}"


def render_service_status(service_name: str, is_healthy: bool,
                          details: str) -> None:
    """Render a service status block in Streamlit."""

    st.subheader(service_name)
    if is_healthy:
        st.success(details)
    else:
        st.error(details)


def render_sovereignty_report(qdrant_ok: bool, ollama_ok: bool) -> None:
    """Display a basic local-processing status report."""

    st.markdown("### Sovereignty Report")
    st.markdown(
        "- Documents are stored on local disk under data/ directories.")
    st.markdown("- Vector storage is local in Qdrant Docker volume.")
    st.markdown("- Model inference and embedding run locally through Ollama.")

    if qdrant_ok and ollama_ok:
        st.success("All core services are local and available.")
    else:
        st.warning("One or more local services are unavailable. "
                   "No cloud fallback is configured.")


def format_chunk_preview(text: str, max_chars: int = 500) -> str:
    """Create a compact chunk preview for UI display."""

    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "..."


def format_citation(chunk: RetrievedChunk) -> str:
    """Create a citation label from source metadata."""

    page_label = chunk.page_number if chunk.page_number is not None else "unknown"
    return f"{chunk.source} (page {page_label})"


def build_final_chunks_cache_key(result: RetrievalResult) -> str:
    """Build stable key from query and final selected chunk IDs."""

    chunk_ids = "|".join(chunk.chunk_id for chunk in result.final_chunks)
    return f"{result.query}::{chunk_ids}"


@st.cache_resource(show_spinner=False)
def get_cached_reranker(model_name: str) -> CrossEncoderReranker:
    """Load and cache a cross-encoder reranker for retrieval."""

    return CrossEncoderReranker(model_name)


@st.cache_resource(show_spinner=False)
def get_cached_answer_generator(
    ollama_base_url: str,
    model_name: str,
) -> OllamaGroundedAnswerGenerator:
    """Load and cache grounded-answer generator for selected final chunks."""

    return OllamaGroundedAnswerGenerator(
        base_url=ollama_base_url,
        model_name=model_name,
    )


@st.cache_data(show_spinner=False)
def get_cached_available_sources(
    qdrant_host: str,
    qdrant_port: int,
    collection_name: str,
) -> list[str]:
    """Load and cache available source filenames from Qdrant."""

    runtime_settings = get_settings().model_copy(
        update={
            "qdrant_host": qdrant_host,
            "qdrant_port": qdrant_port,
            "qdrant_collection": collection_name,
        })
    return list_available_sources(runtime_settings)


def render_chunk_list(
    title: str,
    chunks: list[RetrievedChunk],
    include_rerank_score: bool,
    include_lexical_score: bool = False,
    include_llm_score: bool = False,
) -> None:
    """Render retrieved chunks in expandable citation cards."""

    st.markdown(f"#### {title}")
    if not chunks:
        st.info("No chunks available.")
        return

    for index, chunk in enumerate(chunks, start=1):
        with st.expander(f"{index}. {format_citation(chunk)}",
                         expanded=index <= 2):
            st.write(f"Similarity score: {chunk.similarity_score:.6f}")
            if include_lexical_score and chunk.lexical_score is not None:
                st.write(f"Lexical score: {chunk.lexical_score:.6f}")
            if include_rerank_score and chunk.rerank_score is not None:
                st.write(f"Rerank score: {chunk.rerank_score:.6f}")
            if include_llm_score and chunk.llm_judge_score is not None:
                st.write(f"LLM judge score: {chunk.llm_judge_score:.6f}")
            if include_llm_score and chunk.llm_judge_reason:
                st.caption(f"LLM judge reason: {chunk.llm_judge_reason}")
            st.caption(f"Chunk ID: {chunk.chunk_id}")
            st.write(format_chunk_preview(chunk.text))


def render_retrieval_result(result: RetrievalResult) -> None:
    """Render staged retrieval outputs and final answer-selection chunks."""

    stage_one_col, lexical_col, stage_two_col = st.columns(3)
    with stage_one_col:
        render_chunk_list(
            title="Stage 1 Similarity Candidates",
            chunks=result.similarity_candidates,
            include_rerank_score=False,
            include_lexical_score=True,
        )
    with lexical_col:
        render_chunk_list(
            title="Stage 1b Lexical Selection",
            chunks=result.lexical_candidates,
            include_rerank_score=False,
            include_lexical_score=True,
        )
    with stage_two_col:
        render_chunk_list(
            title="Stage 2 Reranked Selection",
            chunks=result.reranked_chunks,
            include_rerank_score=True,
            include_lexical_score=True,
        )

    st.markdown("#### Final Selection")
    if result.llm_judge_enabled:
        if result.llm_judge_applied:
            st.caption("Stage 3 LLM judge selected the final chunks.")
        else:
            st.caption("Stage 3 LLM judge was enabled but not applied; "
                       "using Stage 2 fallback.")
    else:
        st.caption("LLM judge disabled; using Stage 2 selection path.")

    if result.source_balance_enabled:
        if result.source_balance_applied:
            st.caption("Source-balance applied: final chunks include multiple "
                       "selected sources when available.")
        else:
            st.caption("Source-balance enabled: no multi-source rebalance was "
                       "needed or possible for this run.")

    render_chunk_list(
        title="Chunks Used For Answer Generation",
        chunks=result.final_chunks,
        include_rerank_score=True,
        include_lexical_score=True,
        include_llm_score=result.llm_judge_enabled,
    )


def render_grounded_answer(
    settings: Settings,
    retrieval_result: RetrievalResult,
) -> None:
    """Render grounded answer generation from final selected chunks only."""

    st.markdown("#### Grounded Answer")

    final_chunks = retrieval_result.final_chunks
    if not final_chunks:
        st.info("No final chunks available for answer generation.")
        return

    result_cache_key = build_final_chunks_cache_key(retrieval_result)
    cached_answer: GroundedAnswer | None = None
    stored_payload = st.session_state.get("last_grounded_answer_payload")

    if isinstance(stored_payload, dict):
        stored_key = stored_payload.get("cache_key")
        stored_answer = stored_payload.get("answer")
        if stored_key == result_cache_key and isinstance(
                stored_answer, GroundedAnswer):
            cached_answer = stored_answer

    generate_button_key = (
        f"generate_grounded_answer_{abs(hash(result_cache_key)) % 1_000_000}")
    if st.button("Generate Grounded Answer", key=generate_button_key):
        try:
            with st.spinner(
                    "Generating grounded answer from final selected chunks..."
            ):
                answer_generator = get_cached_answer_generator(
                    ollama_base_url=settings.ollama_base_url,
                    model_name=settings.ollama_model,
                )
                generated_answer = answer_generator.generate(
                    query=retrieval_result.query,
                    chunks=final_chunks,
                )

            st.session_state["last_grounded_answer_payload"] = {
                "cache_key": result_cache_key,
                "answer": generated_answer,
            }
            cached_answer = generated_answer
        except Exception as exc:  # pragma: no cover
            st.error(f"Grounded answer generation failed: {exc}")
            return

    if cached_answer is None:
        st.caption(
            "Generate an answer to synthesize only from the final selected "
            "chunks.")
        return

    st.markdown(cached_answer.text)
    st.caption("Generated by local model "
               f"{cached_answer.model_name} from "
               f"{len(cached_answer.used_chunk_ids)} final chunks.")


def render_retrieval_workbench(
    settings: Settings,
    qdrant_ok: bool,
    ollama_ok: bool,
) -> None:
    """Render staged retrieval controls and citation debug output."""

    st.markdown("### Retrieval Workbench (Phase 3)")
    st.caption(
        "Run similarity retrieval, lexical scoring, cross-encoder reranking, "
        "and optional LLM judging before final generation integration.")

    if not (qdrant_ok and ollama_ok):
        st.info("Start Qdrant and Ollama to enable retrieval workbench.")
        return

    with st.form("retrieval_workbench_form"):
        available_sources = get_cached_available_sources(
            qdrant_host=settings.qdrant_host,
            qdrant_port=settings.qdrant_port,
            collection_name=settings.qdrant_collection,
        )

        query = st.text_area(
            label="Query",
            placeholder=
            "Example: What are obligations for high-risk AI systems?",
            height=90,
        )
        selected_sources = st.multiselect(
            label="Source Filters (optional)",
            options=available_sources,
            help=(
                "Restrict retrieval to one or more specific source PDFs. "
                "Use this when validating answers against a single document."),
        )
        left_col, right_col = st.columns(2)
        with left_col:
            similarity_top_k = st.number_input(
                "Similarity Top-K",
                min_value=1,
                max_value=25,
                value=settings.retrieval_similarity_top_k,
                step=1,
            )
        with right_col:
            lexical_top_k = st.number_input(
                "Lexical Top-K",
                min_value=1,
                max_value=25,
                value=settings.retrieval_lexical_top_k,
                step=1,
            )

        rerank_col, judge_col = st.columns(2)
        with rerank_col:
            rerank_top_k = st.number_input(
                "Rerank Top-K",
                min_value=1,
                max_value=10,
                value=settings.retrieval_rerank_top_k,
                step=1,
            )
        with judge_col:
            judge_top_k = st.number_input(
                "LLM Judge Top-K",
                min_value=1,
                max_value=10,
                value=settings.retrieval_llm_judge_top_k,
                step=1,
            )

        enable_llm_judge = st.checkbox(
            label="Enable LLM Judge (Stage 3)",
            value=settings.retrieval_enable_llm_judge,
            help=(
                "Use local Ollama model as final chunk selector using query, "
                "lexical, and rerank signals."),
        )

        submitted = st.form_submit_button("Run Staged Retrieval")

    if submitted:
        cleaned_query = query.strip()
        if not cleaned_query:
            st.warning("Enter a query before running retrieval.")
            return
        if rerank_top_k > similarity_top_k:
            st.warning("Rerank Top-K cannot be greater than Similarity Top-K.")
            return
        if lexical_top_k > similarity_top_k:
            st.warning(
                "Lexical Top-K cannot be greater than Similarity Top-K.")
            return
        if enable_llm_judge and judge_top_k > similarity_top_k:
            st.warning(
                "LLM Judge Top-K cannot be greater than Similarity Top-K.")
            return

        try:
            spinner_label = (
                "Running similarity, lexical, reranking, and LLM judge..."
                if enable_llm_judge else
                "Running similarity retrieval, lexical scoring, and reranking..."
            )
            with st.spinner(spinner_label):
                reranker = get_cached_reranker(
                    settings.cross_encoder_model_name)
                retrieval_result = retrieve_two_stage(
                    query=cleaned_query,
                    settings=settings,
                    similarity_top_k=int(similarity_top_k),
                    lexical_top_k=int(lexical_top_k),
                    rerank_top_k=int(rerank_top_k),
                    enable_llm_judge=enable_llm_judge,
                    judge_top_k=int(judge_top_k),
                    source_filters=selected_sources or None,
                    reranker=reranker,
                )
            st.session_state["last_retrieval_result"] = retrieval_result

            if selected_sources and not retrieval_result.similarity_candidates:
                st.warning("No chunks found for the selected source filter. "
                           "Try a different query or source file.")
            elif selected_sources:
                final_sources = {
                    chunk.source for chunk in retrieval_result.final_chunks
                }
                missing_sources = sorted(
                    source for source in selected_sources
                    if source not in final_sources
                )
                if missing_sources:
                    active_final_top_k = (
                        int(judge_top_k)
                        if enable_llm_judge and retrieval_result.llm_judge_applied
                        else int(rerank_top_k)
                    )
                    st.warning(
                        "Final Top-K selection does not include all selected "
                        f"sources (Top-K={active_final_top_k}). Missing: "
                        f"{', '.join(missing_sources)}. Increase Rerank Top-K "
                        "or LLM Judge Top-K."
                    )
        except Exception as exc:  # pragma: no cover
            st.error(f"Retrieval failed: {exc}")
            return

    stored_result = st.session_state.get("last_retrieval_result")
    if isinstance(stored_result, RetrievalResult):
        render_retrieval_result(stored_result)
        render_grounded_answer(settings=settings,
                               retrieval_result=stored_result)


def main() -> None:
    """Run the Streamlit application."""

    settings = get_settings()

    st.set_page_config(
        page_title=settings.app_name,
        page_icon="⚖️",
        layout="wide",
    )
    st.title("SovereignLex AI")
    st.caption("Phase 3: Local service validation and staged retrieval")

    qdrant_ok, qdrant_details = check_qdrant_health(settings)
    ollama_ok, ollama_details = check_ollama_health(settings)

    left_col, right_col = st.columns(2)
    with left_col:
        render_service_status("Qdrant", qdrant_ok, qdrant_details)
    with right_col:
        render_service_status("Ollama", ollama_ok, ollama_details)

    if qdrant_ok:
        try:
            created = ensure_qdrant_collection(settings)
            if created:
                st.info(
                    f"Initialized Qdrant collection: {settings.qdrant_collection}"
                )
            else:
                st.info(
                    f"Qdrant collection ready: {settings.qdrant_collection}")
        except Exception as exc:  # pragma: no cover
            st.error(f"Failed to ensure Qdrant collection: {exc}")

    render_sovereignty_report(qdrant_ok=qdrant_ok, ollama_ok=ollama_ok)
    st.divider()
    render_retrieval_workbench(
        settings=settings,
        qdrant_ok=qdrant_ok,
        ollama_ok=ollama_ok,
    )


if __name__ == "__main__":
    main()
