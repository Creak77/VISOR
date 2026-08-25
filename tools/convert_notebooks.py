#!/usr/bin/env python3
"""Convert Jupyter notebooks to dependency-free percent-format Python scripts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def comment_markdown(source: str) -> str:
    """Render Markdown as comments while preserving paragraph breaks."""
    return "\n".join(f"# {line}" if line else "#" for line in source.splitlines())


def clean_code(source: str) -> str:
    """Remove notebook-only package-install commands from a code cell."""
    lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!pip install", "%pip install")):
            lines.append("# Dependencies are declared in pyproject.toml.")
        else:
            lines.append(line)
    return "\n".join(lines)


def convert(source: Path, destination: Path) -> None:
    """Convert one notebook and write a Python script."""
    notebook = json.loads(source.read_text(encoding="utf-8"))
    sections = [
        f"# Generated from {source.name}. Edit the notebook or this script, then keep both in sync.",
        "",
    ]

    for cell in notebook.get("cells", []):
        cell_type = cell.get("cell_type")
        cell_source = "".join(cell.get("source", [])).rstrip()
        if not cell_source:
            continue
        if cell_type == "markdown":
            sections.extend(("# %% [markdown]", comment_markdown(cell_source), ""))
        elif cell_type == "code":
            sections.extend(("# %%", clean_code(cell_source), ""))

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(sections).rstrip() + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a .ipynb file to a percent-format .py file."
    )
    parser.add_argument("source", type=Path, help="Input notebook")
    parser.add_argument("destination", type=Path, help="Output Python file")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(args.source, args.destination)
