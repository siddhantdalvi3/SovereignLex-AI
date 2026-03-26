"""Qdrant initialization helpers."""

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from sovereignlex.config import Settings


def resolve_distance_metric(metric: str) -> Distance:
    """Map a distance metric string to Qdrant Distance enum."""

    normalized_metric = metric.strip().lower()
    metric_map: dict[str, Distance] = {
        "cosine": Distance.COSINE,
        "dot": Distance.DOT,
        "euclid": Distance.EUCLID,
        "manhattan": Distance.MANHATTAN,
    }
    return metric_map.get(normalized_metric, Distance.COSINE)


def create_qdrant_client(settings: Settings) -> QdrantClient:
    """Create a Qdrant client configured for local access."""

    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        timeout=5.0,
    )


def ensure_qdrant_collection(settings: Settings) -> bool:
    """Ensure the configured Qdrant collection exists.

    Returns True when the collection is created, otherwise False.
    """

    client = create_qdrant_client(settings)

    if client.collection_exists(settings.qdrant_collection):
        return False

    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(
            size=settings.embedding_dimensions,
            distance=resolve_distance_metric(settings.distance_metric),
        ),
    )
    return True
