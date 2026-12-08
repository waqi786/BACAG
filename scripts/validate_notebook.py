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
    "def encode_brand_sets(self, reference_sets):",
    'json.loads(row["brand_reference_images"])',
    "self.brand_encoder.encode_brand_sets(brand_reference_images)",
    "def audit_renderer_component_gradients(trainer, batch):",
    '"rng_state": {',
    'EXPERIMENT_SEED = int(os.environ.get("BACAG_EXPERIMENT_SEED", "2026"))',
    'BACAG_EVAL_REFERENCE_TRIPLETS_CSV',
    'INDEPENDENT_EVAL_DATASET = IndependentReferenceRendererDataset(',
    'product_reference_crop_path',
    'product_reference_crop_sha256',
    'product_reference_crop_annotation_id',
    "class SeededEpochSampler(torch.utils.data.Sampler):",
    '"checkpoint_schema": 3',
    '"batch_in_epoch": int(getattr(self, "_checkpoint_batch", 0))',
    "torch.set_rng_state(rng[\"torch\"])",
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
if "generate_for_dataset(INDEPENDENT_EVAL_DATASET" not in generation_cell:
    raise SystemExit("Generation gallery must use the separate evaluation dataset, never training targets.")
if 'Image.open(product_ref_crop_path)' not in dataset_cell:
    raise SystemExit("Product identity conditioning must use verified product-region crops, not full reference advertisements.")
if 'product_reference_crop_path' not in notebook_source:
    raise SystemExit("Notebook is missing product crop provenance.");
for index in (20, 21, 22, 23, 24, 32, 33, 34, 35, 36):
    if notebook["cells"][index].get("cell_type") != "markdown":
        raise SystemExit(f"Legacy exploratory notebook cell {index} must remain disabled.")
dataset_cell = "".join(notebook["cells"][27].get("source", []))
if 'row["brand_reference_image"]' in dataset_cell or 'row["brand_reference_split"]' in dataset_cell:
    raise SystemExit("Renderer dataset still consumes legacy single-reference columns.")
print(f"Notebook syntax and research contracts OK: {checked} code cells")
