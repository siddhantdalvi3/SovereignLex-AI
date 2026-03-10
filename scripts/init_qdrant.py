"""Initialize the configured local Qdrant collection."""

import sys
from pathlib import Path


def main() -> None:
    """Create Qdrant collection if it does not already exist."""

    project_root = Path(__file__).resolve().parents[1]
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from sovereignlex.config import get_settings
    from sovereignlex.qdrant_setup import ensure_qdrant_collection

    settings = get_settings()
    created = ensure_qdrant_collection(settings)

    if created:
        print(f"Created collection: {settings.qdrant_collection}")
    else:
        print(f"Collection already exists: {settings.qdrant_collection}")


if __name__ == "__main__":
    main()
