"""Current README/documentation links must resolve inside the repository."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[2]


def test_local_markdown_links_resolve():
    files = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md")),
             *sorted((ROOT / "host_examples").rglob("*.md"))]
    github_root = "https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/"
    missing = []
    for source in files:
        text = source.read_text(encoding="utf-8")
        for raw in re.findall(r"\]\(([^)]+)\)", text):
            address = raw.strip().split("#", 1)[0]
            if address.startswith(github_root):
                target = (ROOT / unquote(address.removeprefix(github_root))).resolve()
            elif not address or "://" in address or address.startswith(("mailto:", "data:")):
                continue
            else:
                target = (source.parent / unquote(address)).resolve()
            if not target.exists():
                missing.append(f"{source.relative_to(ROOT)}: {raw}")
    assert not missing, "Broken local documentation links:\n" + "\n".join(missing)


def test_documentation_has_current_entry_points():
    for name in ("standalone_app.md", "standalone_training.md", "benchmark_datasets.md",
                 "inference_services.md", "qt_embedding.md", "development/testing.md"):
        assert (ROOT / "docs" / name).is_file()
