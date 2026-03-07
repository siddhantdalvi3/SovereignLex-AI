"""Data models used by the ingestion pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True, frozen=True)
class ExtractedPage:
    """Represent extracted content for one PDF page."""

    source: str
    source_path: str
    page_number: int
    content: str
    table_count: int = 0


@dataclass(slots=True, frozen=True)
class IngestionResult:
    """Summarize one ingestion run for a source document."""

    source_path: Path
    page_count: int
    document_count: int
    chunk_count: int
    collection_name: str
