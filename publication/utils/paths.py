from pathlib import Path


PUBLICATION_DIR = Path(__file__).resolve().parents[1]
SAVED_GRAPHS_DIR = PUBLICATION_DIR / "saved_figures"


def get_saved_graphs_dir() -> Path:
    """Return the shared publication figure output directory."""
    SAVED_GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    return SAVED_GRAPHS_DIR
