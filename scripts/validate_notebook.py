#!/usr/bin/env python3
"""Syntax-check every Python code cell in the BACAG notebook."""
import ast
import json
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "BACAG_End_to_End.ipynb"
notebook = json.loads(path.read_text(encoding="utf-8"))
checked = 0
for index, cell in enumerate(notebook.get("cells", [])):
    if cell.get("cell_type") != "code":
        continue
    source = "".join(cell.get("source", []))
    if not source.strip():
        continue
    try:
        ast.parse(source, filename=f"{path.name}:cell-{index}")
    except SyntaxError as exc:
        raise SystemExit(f"Syntax error in cell {index}: {exc}") from exc
    checked += 1
print(f"Notebook syntax OK: {checked} code cells")
