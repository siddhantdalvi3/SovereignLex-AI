"""Ingestion utilities for PDF loading, semantic chunking, and indexing."""

from sovereignlex.ingestion.models import ExtractedPage, IngestionResult
from sovereignlex.ingestion.pdf_loader import build_documents_from_pages, load_pdf_pages
from sovereignlex.ingestion.pipeline import ingest_pdf_directory, ingest_pdf_file
from sovereignlex.ingestion.semantic_chunking import chunk_documents_semantically

__all__ = [
    "ExtractedPage",
    "IngestionResult",
    "build_documents_from_pages",
    "load_pdf_pages",
    "chunk_documents_semantically",
    "ingest_pdf_file",
    "ingest_pdf_directory",
]
