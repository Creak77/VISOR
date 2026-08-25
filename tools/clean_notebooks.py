#!/usr/bin/env python3
"""Remove outputs and private execution metadata from Jupyter notebooks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def clean(path: Path) -> None:
    """Sanitize one notebook in place while preserving its code and Markdown."""
    notebook = json.loads(path.read_text(encoding="utf-8"))

    metadata = notebook.get("metadata", {})
    notebook["metadata"] = {
        key: metadata[key]
        for key in ("kernelspec", "language_info")
        if key in metadata
    }

    for cell in notebook.get("cells", []):
        cell["metadata"] = {}
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []

    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strip outputs and execution metadata from notebooks in place."
    )
    parser.add_argument("notebooks", nargs="+", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    for notebook_path in args.notebooks:
        clean(notebook_path)
