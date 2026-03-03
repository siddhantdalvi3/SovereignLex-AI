"""Configuration management for SovereignLex AI."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "SovereignLex AI"
    environment: str = "development"

    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"

    qdrant_host: str = "127.0.0.1"
    qdrant_port: int = 6333
    qdrant_collection: str = "sovereignlex_legal_docs"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "mistral"
    ollama_embed_model: str = "mxbai-embed-large"

    embedding_dimensions: int = 1024
    distance_metric: str = "Cosine"
    semantic_breakpoint_percentile_threshold: int = 95
    semantic_buffer_size: int = 1

    retrieval_similarity_top_k: int = 10
    retrieval_lexical_top_k: int = 5
    retrieval_rerank_top_k: int = 3
    retrieval_enforce_source_balance: bool = True
    cross_encoder_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retrieval_enable_llm_judge: bool = False
    retrieval_llm_judge_top_k: int = 3
    retrieval_llm_judge_model: str = ""
    retrieval_llm_judge_temperature: float = 0.0
    retrieval_llm_judge_timeout_seconds: float = 30.0
    retrieval_llm_judge_max_chunk_chars: int = 600

    @property
    def qdrant_url(self) -> str:
        """Return the full HTTP URL for Qdrant."""

        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def ollama_tags_url(self) -> str:
        """Return the Ollama endpoint used for health checks."""

        return f"{self.ollama_base_url}/api/tags"


def ensure_local_directories(settings: Settings) -> None:
    """Create local project directories required for runtime operations."""

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_data_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""

    settings = Settings()
    ensure_local_directories(settings)
    return settings
