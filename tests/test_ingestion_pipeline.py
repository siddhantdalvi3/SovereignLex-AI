"""Tests for ingestion pipeline orchestration."""

from pathlib import Path

from sovereignlex.config import Settings
from sovereignlex.ingestion.models import ExtractedPage, IngestionResult
from sovereignlex.ingestion.pipeline import ingest_pdf_directory, ingest_pdf_file


def test_ingest_pdf_file_runs_orchestration(
    monkeypatch: object,
    tmp_path: Path,
) -> None:
    """Single-file ingestion should execute load, chunk, and upsert steps."""

    pdf_path = tmp_path / "compliance.pdf"
    pdf_path.write_text("placeholder")

    settings = Settings(_env_file=None)

    extracted_pages = [
        ExtractedPage(
            source=pdf_path.name,
            source_path=str(pdf_path.resolve()),
            page_number=1,
            content="Controller obligations are specified in Article 24.",
            table_count=0,
        )
    ]

    monkeypatch.setattr(
        "sovereignlex.ingestion.pipeline.load_pdf_pages",
        lambda _: extracted_pages,
    )
    monkeypatch.setattr(
        "sovereignlex.ingestion.pipeline.build_documents_from_pages",
        lambda _: [object()],
    )
    monkeypatch.setattr(
        "sovereignlex.ingestion.pipeline.chunk_documents_semantically",
        lambda **_: [object(), object(), object()],
    )
    monkeypatch.setattr(
        "sovereignlex.ingestion.pipeline.upsert_chunks_to_qdrant",
        lambda nodes, _settings: len(nodes),
    )

    result = ingest_pdf_file(pdf_path=pdf_path, settings=settings)

    assert result.source_path == pdf_path.resolve()
    assert result.page_count == 1
    assert result.document_count == 1
    assert result.chunk_count == 3
    assert result.collection_name == settings.qdrant_collection


def test_ingest_pdf_directory_orders_files(monkeypatch: object,
                                           tmp_path: Path) -> None:
    """Directory ingestion should process PDF files in stable sorted order."""

    file_b = tmp_path / "b_policy.pdf"
    file_a = tmp_path / "a_policy.pdf"
    file_a.write_text("placeholder")
    file_b.write_text("placeholder")

    settings = Settings(_env_file=None)
    processed_names: list[str] = []

    def fake_ingest(
        pdf_path: Path,
        settings: Settings,
        breakpoint_percentile_threshold: int,
        buffer_size: int,
    ) -> IngestionResult:
        """Record processed file names and return a fixed result."""

        processed_names.append(pdf_path.name)
        return IngestionResult(
            source_path=pdf_path.resolve(),
            page_count=1,
            document_count=1,
            chunk_count=2,
            collection_name=settings.qdrant_collection,
        )

    monkeypatch.setattr(
        "sovereignlex.ingestion.pipeline.ingest_pdf_file",
        fake_ingest,
    )

    results = ingest_pdf_directory(input_dir=tmp_path, settings=settings)

    assert processed_names == ["a_policy.pdf", "b_policy.pdf"]
    assert len(results) == 2
    assert all(result.chunk_count == 2 for result in results)
