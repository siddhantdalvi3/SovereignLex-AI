"""Default Streamlit launcher for SovereignLex AI."""

import sys
from pathlib import Path


def main() -> None:
    """Run the Streamlit app from the package entrypoint."""

    project_root = Path(__file__).resolve().parent
    src_path = project_root / "src"

    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from sovereignlex.main import main as app_main

    app_main()


if __name__ == "__main__":
    main()
