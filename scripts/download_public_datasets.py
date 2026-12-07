#!/usr/bin/env python3
"""Bounded streaming acquisition for public Hugging Face datasets.
Read docs/DATASET_SOURCES.md and upstream terms before use. Images stay local.
"""
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from datasets import load_dataset
from PIL import Image

SOURCES = {
    "cgl-v1": ("creative-graphic-design/CGL-Dataset", None),
    "cgl-v2": ("creative-graphic-design/CGL-Dataset-v2", "default"),
    "creatidesign": ("HuiZhang0812/CreatiDesign_dataset", None),
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def find_image(value):
    if isinstance(value, Image.Image): return value
    if isinstance(value, dict):
        for v in value.values():
            found = find_image(v)
            if found is not None: return found
    if isinstance(value, (list, tuple)):
        for v in value:
            found = find_image(v)
            if found is not None: return found
    return None

def safe_metadata(value):
    if isinstance(value, dict):
        return {str(k): safe_metadata(v) for k, v in value.items() if k.lower() not in {"image", "original_poster", "inpainted_poster"}}
    if isinstance(value, (str, int, float, bool)) or value is None: return value
    if isinstance(value, (list, tuple)): return [safe_metadata(v) for v in value]
    return str(value)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=sorted(SOURCES), required=True)
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument("--split", default="train")
    p.add_argument("--output", type=Path, default=Path("bacag_workspace/data/external"))
    a = p.parse_args()
    if a.max_samples < 1: p.error("--max-samples must be positive")
    dataset_id, config = SOURCES[a.source]
    kwargs = {"split": a.split, "streaming": True}
    if config: kwargs["name"] = config
    print(f"Streaming {dataset_id} ({a.split}); verify rights before training or redistribution.")
    dataset = load_dataset(dataset_id, **kwargs)
    root = a.output / a.source
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.jsonl"
    saved = skipped = 0
    downloaded_at = datetime.now(timezone.utc).isoformat()
    with manifest.open("w", encoding="utf-8") as out:
        for row_index, row in enumerate(dataset):
            if saved >= a.max_samples: break
            image = find_image(row)
            if image is None:
                skipped += 1
                continue
            sample_id = f"{a.source}-{row_index:08d}"
            path = image_dir / f"{sample_id}.jpg"
            image.convert("RGB").save(path, quality=95)
            record = {
                "sample_id": sample_id, "source_dataset": dataset_id,
                "source_record_id": row_index, "source_version": "hub_current_at_download",
                "downloaded_at_utc": downloaded_at, "image_path": path.as_posix(),
                "image_sha256": sha256(path), "width": image.width, "height": image.height,
                "split": a.split, "license_declared": "see_upstream_dataset_card",
                "rights_review_status": "pending", "annotation_status": "unreviewed",
                "source_fields": safe_metadata(row),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved += 1
    print(f"Saved {saved}; skipped rows without a decoded image: {skipped}")
    print(f"Manifest: {manifest}")
    print("A bounded acquisition sample is not a verified benchmark or annotation set.")

if __name__ == "__main__": main()
