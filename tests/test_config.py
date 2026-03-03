"""Tests for configuration and Qdrant setup helpers."""

from pathlib import Path

from qdrant_client.http.models import Distance

from sovereignlex.config import Settings, ensure_local_directories
from sovereignlex.qdrant_setup import resolve_distance_metric


def test_qdrant_url_property() -> None:
    """Qdrant URL should be derived from host and port."""

    settings = Settings(_env_file=None,
                        qdrant_host="localhost",
                        qdrant_port=6333)
    assert settings.qdrant_url == "http://localhost:6333"


def test_local_directories_are_created(tmp_path: Path) -> None:
    """Configured local data directories should be created on disk."""

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        raw_data_dir=tmp_path / "data" / "raw",
        processed_data_dir=tmp_path / "data" / "processed",
        upload_dir=tmp_path / "data" / "uploads",
    )

    ensure_local_directories(settings)

    assert settings.data_dir.exists()
    assert settings.raw_data_dir.exists()
    assert settings.processed_data_dir.exists()
    assert settings.upload_dir.exists()


def test_distance_metric_resolution_defaults_to_cosine() -> None:
    """Unknown distance metrics should safely fall back to cosine."""

    assert resolve_distance_metric("Cosine") == Distance.COSINE
    assert resolve_distance_metric("dot") == Distance.DOT
    assert resolve_distance_metric("unsupported") == Distance.COSINE
