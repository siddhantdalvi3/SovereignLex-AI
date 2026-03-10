"""CLI entrypoint for Phase 2 PDF ingestion."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse CLI options for PDF ingestion."""

    parser = argparse.ArgumentParser(description=(
        "Ingest PDF files into local Qdrant using semantic chunking and "
        "metadata-rich indexing."))
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--file",
        type=Path,
        help="Path to one PDF file.",
    )
    input_group.add_argument(
        "--directory",
        type=Path,
        help="Directory that contains PDF files.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan nested directories when --directory is used.",
    )
    parser.add_argument(
        "--breakpoint-percentile-threshold",
        type=int,
        default=95,
        help="Semantic splitter percentile threshold (default: 95).",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=1,
        help="Semantic splitter sentence buffer size (default: 1).",
    )
    return parser.parse_args()


def print_result(
    source_path: Path,
    page_count: int,
    document_count: int,
    chunk_count: int,
    collection_name: str,
) -> None:
    """Print one ingestion result in a readable format."""

    print("Ingested"
          f"\n  Source: {source_path}"
          f"\n  Pages: {page_count}"
          f"\n  Documents: {document_count}"
          f"\n  Chunks: {chunk_count}"
          f"\n  Collection: {collection_name}")


def main() -> int:
    """Run CLI ingestion flow."""

    project_root = Path(__file__).resolve().parents[1]
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from sovereignlex.ingestion.pipeline import ingest_pdf_directory, ingest_pdf_file

    args = parse_args()

    try:
        if args.file is not None:
            results = [
                ingest_pdf_file(
                    pdf_path=args.file,
                    breakpoint_percentile_threshold=(
                        args.breakpoint_percentile_threshold),
                    buffer_size=args.buffer_size,
                )
            ]
        else:
            results = ingest_pdf_directory(
                input_dir=args.directory,
                recursive=args.recursive,
                breakpoint_percentile_threshold=args.
                breakpoint_percentile_threshold,
                buffer_size=args.buffer_size,
            )

        if not results:
            print("No PDF files found to ingest.")
            return 1

        for result in results:
            print_result(
                source_path=result.source_path,
                page_count=result.page_count,
                document_count=result.document_count,
                chunk_count=result.chunk_count,
                collection_name=result.collection_name,
            )

        total_chunks = sum(result.chunk_count for result in results)
        print(f"\nDone. Ingested {len(results)} file(s), "
              f"{total_chunks} chunk(s) total.")
        return 0
    except Exception as exc:
        print(f"Ingestion failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
