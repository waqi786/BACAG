#!/usr/bin/env python3
"""Create verified same-product reference crops from adjudicated semantic boxes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

ACCEPTED = {"adjudicated", "double_annotator_agreement"}


def load_product_boxes(annotations_jsonl, image_root):
    root = Path(image_root).resolve()
    boxes = {}
    for line_no, line in enumerate(Path(annotations_jsonl).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("verification") not in ACCEPTED:
            raise ValueError(f"line {line_no}: image annotation is not verified/adjudicated")
        image_path = (root / item["image_path"]).resolve()
        if root not in image_path.parents:
            raise ValueError(f"line {line_no}: annotation image path escapes image root")
        if not image_path.is_file():
            raise FileNotFoundError(f"line {line_no}: missing annotated image {image_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        if [width, height] != [item.get("image_width"), item.get("image_height")]:
            raise ValueError(f"line {line_no}: image dimensions disagree with semantic annotation")
        product_regions = [r for r in item.get("regions", []) if r.get("class") == "product"]
        if len(product_regions) != 1:
            raise ValueError(f"line {line_no}: exactly one product region is required for a product-reference crop")
        region = product_regions[0]
        if region.get("verification") not in ACCEPTED:
            raise ValueError(f"line {line_no}: product region is not independently verified/adjudicated")
        bbox = region.get("bbox_xyxy_norm")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"line {line_no}: product bbox must be normalized xyxy")
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"line {line_no}: invalid normalized product bbox")
        key = str(image_path)
        if key in boxes:
            raise ValueError(f"line {line_no}: duplicate semantic annotation for {image_path}")
        boxes[key] = {
            "image_id": item["image_id"],
            "bbox": (x1, y1, x2, y2),
            "width": width,
            "height": height,
        }
    if not boxes:
        raise ValueError("no verified product boxes found")
    return boxes


def crop_product_reference(image_path, annotation, output_path, margin_fraction=0.05):
    if not 0 <= margin_fraction <= 0.5:
        raise ValueError("margin_fraction must be in [0, 0.5]")
    width, height = annotation["width"], annotation["height"]
    x1, y1, x2, y2 = annotation["bbox"]
    left, top = x1 * width, y1 * height
    right, bottom = x2 * width, y2 * height
    pad_x = (right - left) * margin_fraction
    pad_y = (bottom - top) * margin_fraction
    box = (
        max(0, int(round(left - pad_x))),
        max(0, int(round(top - pad_y))),
        min(width, int(round(right + pad_x))),
        min(height, int(round(bottom + pad_y))),
    )
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"empty product crop for {image_path}")
    with Image.open(image_path) as image:
        crop = image.convert("RGB").crop(box)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(output_path, format="JPEG", quality=95, optimize=True)
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return box, digest


def build_crops(triplets_csv, annotations_jsonl, image_root, output_dir,
                output_csv, margin_fraction=0.05):
    root = Path(image_root).resolve()
    out_dir = Path(output_dir).resolve()
    if root not in out_dir.parents:
        raise ValueError("output_dir must be inside image_root so manifests remain portable")
    product_boxes = load_product_boxes(annotations_jsonl, root)
    with Path(triplets_csv).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("triplet manifest is empty")
    result = []
    crop_cache = {}
    for line_no, row in enumerate(rows, 2):
        source = (root / row["product_reference_image"]).resolve()
        if root not in source.parents:
            raise ValueError(f"line {line_no}: product reference escapes image root")
        source_key = str(source)
        if source_key not in product_boxes:
            raise ValueError(f"line {line_no}: no verified product region for {source}")
        annotation = product_boxes[source_key]
        if source_key not in crop_cache:
            key = hashlib.sha256(
                f"{source_key}|{annotation['image_id']}|{annotation['bbox']}".encode("utf-8")
            ).hexdigest()[:20]
            crop_path = out_dir / f"product_ref_{key}.jpg"
            pixel_box, digest = crop_product_reference(
                source, annotation, crop_path, margin_fraction
            )
            crop_cache[source_key] = {
                "path": crop_path.relative_to(root).as_posix(),
                "sha256": digest,
                "image_id": annotation["image_id"],
                "bbox": annotation["bbox"],
                "pixel_box": pixel_box,
            }
        crop = crop_cache[source_key]
        result.append({
            **row,
            "product_reference_crop_path": crop["path"],
            "product_reference_crop_sha256": crop["sha256"],
            "product_reference_crop_annotation_id": crop["image_id"],
            "product_reference_crop_bbox_xyxy_norm": json.dumps(crop["bbox"]),
            "product_reference_crop_bbox_xyxy_px": json.dumps(crop["pixel_box"]),
            "product_reference_crop_margin_fraction": margin_fraction,
        })
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    return {
        "triplet_rows": len(result),
        "unique_product_reference_crops": len(crop_cache),
        "verified_product_boxes": len(product_boxes),
        "margin_fraction": margin_fraction,
        "output_csv": str(output),
        "output_crop_dir": str(out_dir),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triplets", required=True)
    ap.add_argument("--annotations", required=True, help="Adjudicated semantic annotations JSONL")
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--output-dir", required=True, help="Must be inside image-root")
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--margin-fraction", type=float, default=0.05)
    args = ap.parse_args()
    report = build_crops(
        args.triplets, args.annotations, args.image_root,
        args.output_dir, args.output_csv, args.margin_fraction,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
