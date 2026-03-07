"""Tests for semantic chunking embedding configuration."""

from sovereignlex.config import Settings
from sovereignlex.ingestion.semantic_chunking import (
    EMBED_INPUT_CHAR_CAP,
    TruncatingOllamaEmbedding,
    cap_text_for_embedding,
    create_ollama_embedding_model,
)


def test_create_ollama_embedding_model_uses_truncating_wrapper() -> None:
    """Embedding factory should return truncation-enforced Ollama adapter."""

    settings = Settings(_env_file=None)

    embedding_model = create_ollama_embedding_model(settings)

    assert isinstance(embedding_model, TruncatingOllamaEmbedding)


def test_cap_text_for_embedding_limits_length() -> None:
    """Cap helper should enforce the configured maximum length."""

    input_text = "x" * (EMBED_INPUT_CHAR_CAP + 25)

    capped_text = cap_text_for_embedding(input_text)

    assert len(capped_text) == EMBED_INPUT_CHAR_CAP
