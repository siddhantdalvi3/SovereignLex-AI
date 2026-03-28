"""PDF extraction helpers for legal text and table-aware ingestion."""

from collections.abc import Sequence
from pathlib import Path

import pdfplumber
from llama_index.core.schema import Document

from sovereignlex.ingestion.models import ExtractedPage


def normalize_cell(value: object | None) -> str:
    """Normalize one table cell value for markdown conversion."""

    if value is None:
        return ""

    return " ".join(str(value).split())


def table_to_markdown(table: Sequence[Sequence[object | None]]) -> str:
    """Convert a PDF table matrix into a markdown table."""

    normalized_rows = [
        [normalize_cell(cell) for cell in row]
        for row in table
        if row and any(normalize_cell(cell) for cell in row)
    ]
    if not normalized_rows:
        return ""

    max_columns = max(len(row) for row in normalized_rows)
    padded_rows = [
        row + [""] * (max_columns - len(row))
        for row in normalized_rows
    ]

    header_row = padded_rows[0]
    divider_row = ["---"] * max_columns

    markdown_lines = [
        "| " + " | ".join(header_row) + " |",
        "| " + " | ".join(divider_row) + " |",
    ]
    for row in padded_rows[1:]:
        markdown_lines.append("| " + " | ".join(row) + " |")

    return "\n".join(markdown_lines)


def load_pdf_pages(pdf_path: Path) -> list[ExtractedPage]:
    """Extract combined text and table content from each PDF page."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {pdf_path}")

    extracted_pages: list[ExtractedPage] = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            table_data = page.extract_tables() or []

            table_blocks: list[str] = []
            for table_index, table in enumerate(table_data, start=1):
                markdown_table = table_to_markdown(table)
                if markdown_table:
                    table_blocks.append(
                        f"Table {table_index} (page {page_number})\n{markdown_table}"
                    )

            combined_blocks = [block for block in [page_text, *table_blocks] if block]
            if not combined_blocks:
                continue

            extracted_pages.append(
                ExtractedPage(
                    source=pdf_path.name,
                    source_path=str(pdf_path.resolve()),
                    page_number=page_number,
                    content="\n\n".join(combined_blocks),
                    table_count=len(table_blocks),
                )
            )

    return extracted_pages


def build_documents_from_pages(pages: Sequence[ExtractedPage]) -> list[Document]:
    """Convert extracted pages into LlamaIndex documents with metadata."""

    documents: list[Document] = []
    for page in pages:
        documents.append(
            Document(
                text=page.content,
                metadata={
                    "source": page.source,
                    "source_path": page.source_path,
                    "page_number": page.page_number,
                },
            )
        )

    return documents
