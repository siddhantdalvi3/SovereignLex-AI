"""Debug utility for inspecting retrieved chunks and citation metadata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sovereignlex.retrieval.models import RetrievedChunk


def shorten_text(text: str, preview_chars: int) -> str:
    """Return a compact single-line preview for terminal output."""

    normalized = " ".join(text.split())
    if len(normalized) <= preview_chars:
        return normalized
    return normalized[:preview_chars].rstrip() + "..."


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for retrieval debugging."""

    parser = argparse.ArgumentParser(description=(
        "Run staged retrieval against local Qdrant and print selected "
        "chunks with source and page_number metadata."))
    parser.add_argument(
        "--query",
        required=True,
        help="Natural-language query used for retrieval.",
    )
    parser.add_argument(
        "--similarity-top-k",
        type=int,
        default=10,
        help="Number of chunks to return from similarity search (default: 10).",
    )
    parser.add_argument(
        "--lexical-top-k",
        type=int,
        default=5,
        help="Number of chunks to keep for lexical ranking (default: 5).",
    )
    parser.add_argument(
        "--rerank-top-k",
        type=int,
        default=3,
        help=
        "Number of chunks to keep after cross-encoder reranking (default: 3).",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=280,
        help="Maximum number of characters to print per chunk (default: 280).",
    )
    parser.add_argument(
        "--source",
        action="append",
        dest="source_filters",
        default=None,
        help=("Restrict retrieval to a source filename. "
              "Repeat --source to include multiple files."),
    )
    parser.add_argument(
        "--enable-llm-judge",
        action="store_true",
        help="Enable local LLM judge as optional Stage 3 final selector.",
    )
    parser.add_argument(
        "--judge-top-k",
        type=int,
        default=3,
        help="Number of chunks to keep after LLM judge (default: 3).",
    )
    return parser.parse_args()


def print_chunks(
    title: str,
    chunks: list[RetrievedChunk],
    preview_chars: int,
    include_rerank_score: bool,
    include_lexical_score: bool = False,
    include_llm_score: bool = False,
) -> None:
    """Print retrieved chunks in a citation-oriented debug format."""

    print(title)
    if not chunks:
        print("  none\n")
        return

    for index, chunk in enumerate(chunks, start=1):
        preview = shorten_text(chunk.text, preview_chars)
        print(f"[{index}] similarity_score={chunk.similarity_score:.6f}")
        if include_lexical_score:
            lexical_score = (chunk.lexical_score
                             if chunk.lexical_score is not None else 0.0)
            print(f"    lexical_score={lexical_score:.6f}")
        if include_rerank_score:
            rerank_score = (chunk.rerank_score
                            if chunk.rerank_score is not None else 0.0)
            print(f"    rerank_score={rerank_score:.6f}")
        if include_llm_score:
            llm_score = (chunk.llm_judge_score
                         if chunk.llm_judge_score is not None else 0.0)
            print(f"    llm_judge_score={llm_score:.6f}")
            if chunk.llm_judge_reason:
                print(f"    llm_judge_reason={chunk.llm_judge_reason}")
        print(f"    source={chunk.source}")
        print(f"    page_number={chunk.page_number}")
        print(f"    chunk_id={chunk.chunk_id}")
        print(f"    preview={preview}\n")


def run_retrieval_debug(
    query: str,
    similarity_top_k: int,
    lexical_top_k: int,
    rerank_top_k: int,
    enable_llm_judge: bool,
    judge_top_k: int,
    preview_chars: int,
    source_filters: list[str] | None,
) -> int:
    """Execute staged retrieval and print citation metadata."""

    project_root = Path(__file__).resolve().parents[1]
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from sovereignlex.config import get_settings
    from sovereignlex.retrieval.pipeline import retrieve_two_stage

    settings = get_settings()
    retrieval_result = retrieve_two_stage(
        query=query,
        settings=settings,
        similarity_top_k=similarity_top_k,
        lexical_top_k=lexical_top_k,
        rerank_top_k=rerank_top_k,
        enable_llm_judge=enable_llm_judge,
        judge_top_k=judge_top_k,
        source_filters=source_filters,
    )

    if not retrieval_result.similarity_candidates:
        print("No chunks found for this query.")
        return 1

    print(f"Query: {query}")
    print(f"Similarity Top-K: {similarity_top_k}")
    print(f"Lexical Top-K: {lexical_top_k}")
    print(f"Rerank Top-K: {rerank_top_k}")
    print(f"Cross-Encoder: {settings.cross_encoder_model_name}")
    print(f"LLM Judge Enabled: {enable_llm_judge}")
    if enable_llm_judge:
        judge_model_name = settings.retrieval_llm_judge_model or settings.ollama_model
        print(f"LLM Judge Model: {judge_model_name}")
        print(f"LLM Judge Top-K: {judge_top_k}")
    if source_filters:
        print(f"Source Filters: {', '.join(source_filters)}")
    print(f"Collection: {settings.qdrant_collection}\n")

    print_chunks(
        title="Stage 1: Similarity Candidates",
        chunks=retrieval_result.similarity_candidates,
        preview_chars=preview_chars,
        include_rerank_score=False,
        include_lexical_score=True,
    )
    print_chunks(
        title="Stage 1b: Lexical Selection",
        chunks=retrieval_result.lexical_candidates,
        preview_chars=preview_chars,
        include_rerank_score=False,
        include_lexical_score=True,
    )
    print_chunks(
        title="Stage 2: Reranked Selection",
        chunks=retrieval_result.reranked_chunks,
        preview_chars=preview_chars,
        include_rerank_score=True,
        include_lexical_score=True,
    )

    if enable_llm_judge:
        print_chunks(
            title="Stage 3: LLM Judge Selection",
            chunks=retrieval_result.llm_judged_chunks,
            preview_chars=preview_chars,
            include_rerank_score=True,
            include_lexical_score=True,
            include_llm_score=True,
        )
        if not retrieval_result.llm_judge_applied:
            print("LLM judge fallback: using stage-2 reranked selection.\n")

    print_chunks(
        title="Final Selection",
        chunks=retrieval_result.final_chunks,
        preview_chars=preview_chars,
        include_rerank_score=True,
        include_lexical_score=True,
        include_llm_score=enable_llm_judge,
    )

    return 0


def main() -> int:
    """Entrypoint for retrieval debug execution."""

    args = parse_args()
    return run_retrieval_debug(
        query=args.query,
        similarity_top_k=args.similarity_top_k,
        lexical_top_k=args.lexical_top_k,
        rerank_top_k=args.rerank_top_k,
        enable_llm_judge=args.enable_llm_judge,
        judge_top_k=args.judge_top_k,
        preview_chars=args.preview_chars,
        source_filters=args.source_filters,
    )


if __name__ == "__main__":
    raise SystemExit(main())
