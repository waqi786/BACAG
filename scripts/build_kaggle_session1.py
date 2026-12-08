#!/usr/bin/env python3
"""Build the Kaggle Session 1 notebook (GPU smoke test) as kaggle/bacag_session1_smoke.ipynb.

The notebook is a single code cell, so it can be pasted and run as one unit.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MD_INTRO = """# BACAG Session 1: GPU smoke test

Purpose: check that the identity and brand terms send finite, non-zero gradients to their own SDXL LoRA adapters, and nothing else.

Not in this session: the layout term (cross-attention) and the text term (OCR). The smoke script reports both as not implemented and exits non-zero until they are added.

Nothing here produces a paper result. Record the GPU type, the peak memory, and the JSON output, then stop."""

CODE = '''
import os, json, subprocess, sys
REPO = "/kaggle/working/BACAG"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/waqi786/BACAG.git", REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull", "-q", "origin", "main"], check=True)
subprocess.run(["git", "-C", REPO, "log", "--oneline", "-1"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "peft", "accelerate", "safetensors", "pytest"], check=True)
import torch
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_sdxl_smoke.py", "tests/test_renderer_objectives.py", "tests/test_renderer_train.py", "tests/test_preflight.py", "tests/test_generate_synthetic_brands.py", "tests/test_layout_attention.py", "tests/test_ocr_crnn.py"], check=True, cwd=REPO)
if not torch.cuda.is_available():
    raise SystemExit("No GPU. Turn on a GPU accelerator in the notebook settings, then run again.")
subprocess.run([sys.executable, "scripts/generate_synthetic_brands.py", "--output", "/kaggle/working/synth", "--brands", "2", "--products-per-brand", "1", "--ads-per-product", "2"], check=True, cwd=REPO)
subprocess.run([sys.executable, "scripts/generate_synthetic_brands.py", "--output", "/kaggle/working/synth_ocr", "--brands", "20", "--products-per-brand", "2", "--ads-per-product", "8", "--seed", "17"], check=True, cwd=REPO)
os.makedirs("/kaggle/working/out", exist_ok=True)
subprocess.run([sys.executable, "scripts/train_ocr_crnn.py", "--annotations", "/kaggle/working/synth_ocr/annotations.jsonl", "--image-root", "/kaggle/working/synth_ocr", "--steps", "6000", "--output", REPO + "/bacag_workspace/checkpoints/ocr_crnn.pt", "--metrics", "/kaggle/working/out/ocr_metrics.json"], check=True, cwd=REPO)
print(open("/kaggle/working/out/ocr_metrics.json").read())
manifest = json.loads(open("/kaggle/working/synth/manifest.jsonl").readline())
smoke = subprocess.run([sys.executable, "scripts/sdxl_smoke.py", "--image", "/kaggle/working/synth/" + manifest["image_path"], "--resolution", "512", "--rank", "4", "--output", "/kaggle/working/out/sdxl_smoke.json"], cwd=REPO)
print("sdxl smoke exit code:", smoke.returncode)
if os.path.exists("/kaggle/working/out/sdxl_smoke.json"):
    print(open("/kaggle/working/out/sdxl_smoke.json").read())
for mode in ("joint", "sequential"):
    subprocess.run([sys.executable, "scripts/renderer_train.py", "--mode", mode, "--backend", "stub", "--steps", "3", "--output", f"/kaggle/working/out/stub_{mode}.json"], check=True, cwd=REPO)
print("done")
'''

MD_RECORD = """## What to record

- The GPU name and the peak memory from `sdxl_smoke.json`.
- `passed_implemented_terms` and each term's `status` in `joint_groups`.
- The `isolated_terms` block, to show that each term only moves its own adapter.
- Any traceback, pasted in full."""


def main():
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": MD_INTRO.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": CODE.splitlines(keepends=True)},
        {"cell_type": "markdown", "metadata": {}, "source": MD_RECORD.splitlines(keepends=True)},
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                     "language_info": {"name": "python"}, "accelerator": "GPU"},
        "cells": cells,
    }
    out = ROOT / "kaggle" / "bacag_session1_smoke.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
