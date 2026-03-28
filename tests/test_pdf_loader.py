"""Tests for PDF loading and document conversion."""

from pathlib import Path

from sovereignlex.ingestion.models import ExtractedPage
from sovereignlex.ingestion.pdf_loader import (
    build_documents_from_pages,
    load_pdf_pages,
    table_to_markdown,
)


class FakePage:
    """Minimal fake PDF page for extraction tests."""

    def __init__(
        self,
        text: str,
        tables: list[list[list[object | None]]],
    ) -> None:
        """Store fake text and tables for one page."""

        self._text = text
        self._tables = tables

    def extract_text(self) -> str:
        """Return fake page text."""

        return self._text

    def extract_tables(self) -> list[list[list[object | None]]]:
        """Return fake table matrix data."""

        return self._tables


class FakePdf:
    """Context-manager fake object that mimics pdfplumber output."""

    def __init__(self, pages: list[FakePage]) -> None:
        """Store fake pages."""

        self.pages = pages

    def __enter__(self) -> "FakePdf":
        """Enter fake PDF context."""

        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        """Exit fake PDF context."""

        return False


def test_table_to_markdown_builds_header_and_rows() -> None:
    """Table conversion should output markdown with header separator."""

    table = [
        ["Article", "Requirement"],
        ["5", "Lawful basis"],
    ]

    markdown = table_to_markdown(table)

    assert "| Article | Requirement |" in markdown
    assert "| --- | --- |" in markdown
    assert "| 5 | Lawful basis |" in markdown


def test_load_pdf_pages_combines_text_and_tables(
    monkeypatch: object,
    tmp_path: Path,
) -> None:
    """Page extraction should preserve text and table context blocks."""

    pdf_path = tmp_path / "gdpr_excerpt.pdf"
    pdf_path.write_text("placeholder")

    fake_pdf = FakePdf(pages=[
        FakePage(
            text="Article 6 defines legal grounds for processing.",
            tables=[[["Clause", "Meaning"], ["a", "Consent"]]],
        )
    ])

    import sovereignlex.ingestion.pdf_loader as pdf_loader

    monkeypatch.setattr(
        pdf_loader.pdfplumber,
        "open",
        lambda _: fake_pdf,
    )

    extracted_pages = load_pdf_pages(pdf_path)

    assert len(extracted_pages) == 1
    assert extracted_pages[0].page_number == 1
    assert "Article 6 defines" in extracted_pages[0].content
    assert "Table 1 (page 1)" in extracted_pages[0].content
    assert "| Clause | Meaning |" in extracted_pages[0].content


def test_build_documents_from_pages_includes_source_metadata(
        tmp_path: Path) -> None:
    """Document metadata should include source file and page number."""

    pages = [
        ExtractedPage(
            source="gdpr_excerpt.pdf",
            source_path=str((tmp_path / "gdpr_excerpt.pdf").resolve()),
            page_number=4,
            content="Data subjects have the right to access.",
            table_count=0,
        )
    ]

    documents = build_documents_from_pages(pages)

    assert len(documents) == 1
    assert documents[0].metadata["source"] == "gdpr_excerpt.pdf"
    assert documents[0].metadata["page_number"] == 4
