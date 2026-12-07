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
# Research-critical contract checks: the target image may supervise diffusion,
# but it must not be a planner conditioning input at training or inference.
all_source = "\\n".join("".join(c.get("source", [])) for c in notebook.get("cells", []) if c.get("cell_type") == "code")
required = [
    "def encode_scene_prompts(self, prompts):",
    'scene_prompt = (row.get("scene_prompt") or "").strip()',
    "self.scene_text_encoder.encode_scene_prompts(list(scene_prompts))",
    "self.scene_text_encoder.encode_scene_prompts([scene_prompt])",
    'expected_reference_split = "support" if row["target_split"] == "heldout_brand" else "train"',
]
for marker in required:
    if marker not in all_source:
        raise SystemExit(f"Missing research-critical notebook contract: {marker}")
renderer_cell = "".join(notebook["cells"][28].get("source", []))
if "self.scene_text_encoder.encode_scene(images)" in renderer_cell:
    raise SystemExit("Target-image scene conditioning remains in renderer training.")
generation_cell = "".join(notebook["cells"][30].get("source", []))
if "def generate_one(self, target_image" in generation_cell:
    raise SystemExit("Inference API still accepts target_image as a planner condition.")
print(f"Notebook syntax and research contracts OK: {checked} code cells")
