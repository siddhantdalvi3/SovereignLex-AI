"""Similarity retrieval from local Qdrant."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from qdrant_client.http import models as qdrant_models

from sovereignlex.config import Settings
from sovereignlex.ingestion.semantic_chunking import create_ollama_embedding_model
from sovereignlex.qdrant_setup import create_qdrant_client
from sovereignlex.retrieval.models import RetrievedChunk


def _extract_text_from_payload(payload: dict[str, Any]) -> str:
    """Extract chunk text from payload produced by LlamaIndex."""

    text_value = payload.get("text")
    if isinstance(text_value, str) and text_value.strip():
        return text_value

    node_content = payload.get("_node_content")
    if not isinstance(node_content, str):
        return ""

    try:
        parsed_node = json.loads(node_content)
    except json.JSONDecodeError:
        return ""

    parsed_text = parsed_node.get("text")
    if isinstance(parsed_text, str):
        return parsed_text
    return ""


def _extract_metadata_from_node_content(
        payload: dict[str, Any]) -> dict[str, Any]:
    """Extract metadata block from serialized node payload."""

    node_content = payload.get("_node_content")
    if not isinstance(node_content, str):
        return {}

    try:
        parsed_node = json.loads(node_content)
    except json.JSONDecodeError:
        return {}

    metadata = parsed_node.get("metadata")
    if isinstance(metadata, dict):
        return metadata
    return {}


def _parse_page_number(value: Any) -> int | None:
    """Convert page number payload values to int when possible."""

    if isinstance(value, int):
        return value

    if isinstance(value, str) and value.isdigit():
        return int(value)

    return None


def _normalize_source_filters(
        source_filters: Sequence[str] | None) -> list[str]:
    """Normalize source filter values by trimming and removing empty entries."""

    if source_filters is None:
        return []

    return sorted(
        {source.strip()
         for source in source_filters if source.strip()})


def build_source_filter(
    source_filters: Sequence[str] | None, ) -> qdrant_models.Filter | None:
    """Build a Qdrant filter that restricts retrieval to selected source files."""

    normalized_filters = _normalize_source_filters(source_filters)
    if not normalized_filters:
        return None

    if len(normalized_filters) == 1:
        match: qdrant_models.MatchAny | qdrant_models.MatchValue = (
            qdrant_models.MatchValue(value=normalized_filters[0]))
    else:
        match = qdrant_models.MatchAny(any=normalized_filters)

    return qdrant_models.Filter(
        must=[qdrant_models.FieldCondition(
            key="source",
            match=match,
        )])


def parse_scored_point(point: Any) -> RetrievedChunk:
    """Map one Qdrant scored point into a typed retrieval chunk."""

    payload = point.payload or {}
    node_metadata = _extract_metadata_from_node_content(payload)

    source_value = payload.get("source",
                               node_metadata.get("source", "unknown"))
    page_number_value = payload.get(
        "page_number",
        node_metadata.get("page_number"),
    )
    source_path_value = payload.get("source_path",
                                    node_metadata.get("source_path"))

    source = source_value if isinstance(source_value, str) else "unknown"
    source_path = source_path_value if isinstance(source_path_value,
                                                  str) else None

    return RetrievedChunk(
        chunk_id=str(point.id),
        text=_extract_text_from_payload(payload),
        source=source,
        page_number=_parse_page_number(page_number_value),
        source_path=source_path,
        similarity_score=float(point.score),
        metadata=dict(payload),
    )


def similarity_search(
    query: str,
    settings: Settings,
    top_k: int,
    source_filters: Sequence[str] | None = None,
) -> list[RetrievedChunk]:
    """Retrieve Top-K chunks by vector similarity from local Qdrant."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    embedding_model = create_ollama_embedding_model(settings)
    query_embedding = embedding_model.get_query_embedding(query)

    client = create_qdrant_client(settings)
    response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_embedding,
        query_filter=build_source_filter(source_filters),
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    )

    return [parse_scored_point(point) for point in response.points]


def list_available_sources(settings: Settings) -> list[str]:
    """Return sorted unique source filenames currently present in Qdrant."""

    client = create_qdrant_client(settings)
    sources: set[str] = set()
    offset: qdrant_models.ExtendedPointId | None = None

    while True:
        records, next_offset = client.scroll(
            collection_name=settings.qdrant_collection,
            offset=offset,
            limit=256,
            with_payload=["source"],
            with_vectors=False,
        )

        for record in records:
            payload = record.payload or {}
            source_value = payload.get("source")
            if isinstance(source_value, str) and source_value.strip():
                sources.add(source_value)

        if next_offset is None or not records:
            break

        offset = next_offset

    return sorted(sources)
