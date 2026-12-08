#!/usr/bin/env python3
"""Build the Kaggle Session 1 notebook (GPU smoke test) as kaggle/bacag_session1_smoke.ipynb."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MD_INTRO = """# BACAG Session 1: GPU smoke test

Purpose: check that the identity and brand terms send finite, non-zero gradients to their own SDXL LoRA adapters, and nothing else.

Not in this session: the layout term (cross-attention) and the text term (OCR). The smoke script reports both as not implemented and exits non-zero until they are added.

Nothing here produces a paper result. Record the GPU type, the peak memory, and the JSON output, then stop."""

CELLS = [
    ("markdown", MD_INTRO),
    ("code", """import os, subprocess, sys
REPO = "/kaggle/working/BACAG"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/waqi786/BACAG.git", REPO], check=True)
os.chdir(REPO)
print(subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout)"""),
    ("code", """import subprocess, sys
REPO = "/kaggle/working/BACAG"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "diffusers==0.30.0", "peft", "accelerate", "safetensors", "pytest"], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_sdxl_smoke.py", "tests/test_renderer_objectives.py", "tests/test_renderer_train.py", "tests/test_preflight.py", "tests/test_generate_synthetic_brands.py"], check=True, cwd=REPO)"""),
    ("code", """import subprocess, sys, torch
REPO = "/kaggle/working/BACAG"
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
if not torch.cuda.is_available():
    raise SystemExit("Turn on a GPU accelerator in the notebook settings, then run again.")
subprocess.run([sys.executable, "scripts/generate_synthetic_brands.py", "--output", "/kaggle/working/synth", "--brands", "2", "--products-per-brand", "1", "--ads-per-product", "2"], check=True, cwd=REPO)"""),
    ("code", """import json, subprocess, sys
REPO = "/kaggle/working/BACAG"
manifest = json.loads(open("/kaggle/working/synth/manifest.jsonl").readline())
image = "/kaggle/working/synth/" + manifest["image_path"]
subprocess.run([sys.executable, "scripts/sdxl_smoke.py", "--image", image, "--resolution", "512", "--rank", "4", "--output", "/kaggle/working/out/sdxl_smoke.json"], check=False, cwd=REPO)
print(open("/kaggle/working/out/sdxl_smoke.json").read())"""),
    ("code", """import subprocess, sys
for mode in ("joint", "sequential"):
    subprocess.run([sys.executable, "scripts/renderer_train.py", "--mode", mode, "--backend", "stub", "--steps", "3", "--output", f"/kaggle/working/out/stub_{mode}.json"], check=True, cwd=REPO)"""),
    ("markdown", """## What to record

- GPU name and peak memory from `sdxl_smoke.json`.
- `passed_implemented_terms` and each term's `status` in `joint_groups`.
- The `isolated_terms` block, to show that each term only moves its own adapter.
- Any traceback, pasted in full.

A `not_implemented` list with layout and text is expected at this stage. A `fail` status or a traceback means the plumbing needs fixing before Session 2."""),
]


def cell(kind, text):
    lines = text.splitlines(keepends=True)
    base = {"metadata": {}, "source": lines}
    if kind == "markdown":
        return {"cell_type": "markdown", **base}
    return {"cell_type": "code", "execution_count": None, "outputs": [], **base}


def main():
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                     "language_info": {"name": "python"}, "accelerator": "GPU"},
        "cells": [cell(k, t) for k, t in CELLS],
    }
    out = ROOT / "kaggle" / "bacag_session1_smoke.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
