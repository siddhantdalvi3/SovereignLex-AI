"""Pipeline orchestration for PDF ingestion into local Qdrant."""

from collections.abc import Sequence
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import BaseNode
from llama_index.vector_stores.qdrant import QdrantVectorStore

from sovereignlex.config import Settings, get_settings
from sovereignlex.ingestion.models import IngestionResult
from sovereignlex.ingestion.pdf_loader import build_documents_from_pages, load_pdf_pages
from sovereignlex.ingestion.semantic_chunking import (
    chunk_documents_semantically,
    create_ollama_embedding_model,
)
from sovereignlex.qdrant_setup import create_qdrant_client, ensure_qdrant_collection


def upsert_chunks_to_qdrant(nodes: Sequence[BaseNode], settings: Settings) -> int:
    """Upsert semantic chunks into the configured local Qdrant collection."""

    if not nodes:
        return 0

    ensure_qdrant_collection(settings)

    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_collection,
        client=create_qdrant_client(settings),
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex(
        nodes=list(nodes),
        storage_context=storage_context,
        embed_model=create_ollama_embedding_model(settings),
        show_progress=False,
    )

    return len(nodes)


def ingest_pdf_file(
    pdf_path: Path,
    settings: Settings | None = None,
    breakpoint_percentile_threshold: int | None = None,
    buffer_size: int | None = None,
) -> IngestionResult:
    """Ingest one PDF into Qdrant with semantic chunking and metadata."""

    runtime_settings = settings or get_settings()
    resolved_breakpoint = (
        runtime_settings.semantic_breakpoint_percentile_threshold
        if breakpoint_percentile_threshold is None
        else breakpoint_percentile_threshold
    )
    resolved_buffer_size = (
        runtime_settings.semantic_buffer_size
        if buffer_size is None
        else buffer_size
    )

    extracted_pages = load_pdf_pages(pdf_path)
    if not extracted_pages:
        raise ValueError(
            f"No extractable text/table content found in document: {pdf_path}"
        )

    documents = build_documents_from_pages(extracted_pages)
    semantic_nodes = chunk_documents_semantically(
        documents=documents,
        settings=runtime_settings,
        breakpoint_percentile_threshold=resolved_breakpoint,
        buffer_size=resolved_buffer_size,
    )
    upserted_count = upsert_chunks_to_qdrant(semantic_nodes, runtime_settings)

    return IngestionResult(
        source_path=pdf_path.resolve(),
        page_count=len(extracted_pages),
        document_count=len(documents),
        chunk_count=upserted_count,
        collection_name=runtime_settings.qdrant_collection,
    )


def ingest_pdf_directory(
    input_dir: Path,
    settings: Settings | None = None,
    recursive: bool = False,
    breakpoint_percentile_threshold: int | None = None,
    buffer_size: int | None = None,
) -> list[IngestionResult]:
    """Ingest all PDF files from a directory into Qdrant."""

    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    pattern = "**/*.pdf" if recursive else "*.pdf"
    pdf_paths = sorted(path for path in input_dir.glob(pattern) if path.is_file())

    runtime_settings = settings or get_settings()
    return [
        ingest_pdf_file(
            pdf_path=pdf_path,
            settings=runtime_settings,
            breakpoint_percentile_threshold=breakpoint_percentile_threshold,
            buffer_size=buffer_size,
        )
        for pdf_path in pdf_paths
    ]
