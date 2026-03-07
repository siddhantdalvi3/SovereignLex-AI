"""Semantic chunking for legal documents."""

from collections.abc import Sequence

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core.schema import BaseNode, Document
from llama_index.embeddings.ollama import OllamaEmbedding

from sovereignlex.config import Settings

EMBED_INPUT_CHAR_CAP = 1200


def cap_text_for_embedding(text: str,
                           max_chars: int = EMBED_INPUT_CHAR_CAP) -> str:
    """Cap embedding input length to a stable upper bound for local Ollama."""

    return text if len(text) <= max_chars else text[:max_chars]


class TruncatingOllamaEmbedding(OllamaEmbedding):
    """Ollama embedding client that enforces truncation for long legal text."""

    def get_general_text_embedding(self, texts: str) -> list[float]:
        """Embed one text input with truncate enabled."""

        safe_text = cap_text_for_embedding(texts)
        result = self._client.embed(
            model=self.model_name,
            input=safe_text,
            truncate=True,
            options=self.ollama_additional_kwargs,
            keep_alive=self.keep_alive,
        )
        return result.embeddings[0]

    def get_general_text_embeddings(self,
                                    texts: list[str]) -> list[list[float]]:
        """Embed many text inputs with truncate enabled."""

        safe_texts = [cap_text_for_embedding(text) for text in texts]
        result = self._client.embed(
            model=self.model_name,
            input=safe_texts,
            truncate=True,
            options=self.ollama_additional_kwargs,
            keep_alive=self.keep_alive,
        )
        return result.embeddings


def create_ollama_embedding_model(settings: Settings) -> BaseEmbedding:
    """Create the Ollama embedding model used for chunking and indexing."""

    return TruncatingOllamaEmbedding(
        model_name=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )


def chunk_documents_semantically(
    documents: Sequence[Document],
    settings: Settings,
    breakpoint_percentile_threshold: int = 95,
    buffer_size: int = 1,
) -> list[BaseNode]:
    """Create semantic chunks while preserving legal context boundaries."""

    if not documents:
        return []

    embedding_model = create_ollama_embedding_model(settings)
    parser = SemanticSplitterNodeParser.from_defaults(
        embed_model=embedding_model,
        breakpoint_percentile_threshold=breakpoint_percentile_threshold,
        buffer_size=buffer_size,
        include_metadata=True,
    )

    nodes = parser.get_nodes_from_documents(list(documents))
    for node in nodes:
        node.metadata["chunking_strategy"] = "semantic"

    return nodes
