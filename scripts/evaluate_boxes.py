#!/usr/bin/env python3
"""Evaluate semantic layout predictions from a JSONL file.

Each line must contain:
{"image_id":"...", "class":"product", "gt":[x1,y1,x2,y2],
 "pred":[x1,y1,x2,y2]}
Coordinates must be normalized xyxy in [0,1]. Missing predictions should be
represented with pred=null. This script reports per-class IoU and center error.
Bootstrap resampling is over image IDs, not individual boxes.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def iou(a, b):
    if a is None or b is None:
        return 0.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def center_error(a, b):
    if a is None or b is None:
        return math.sqrt(2.0)
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return math.dist(ca, cb)


def validate_box(box, name):
    if box is None:
        return
    if len(box) != 4 or any(not isinstance(v, (int, float)) for v in box):
        raise ValueError(f"{name} must be null or four numeric xyxy values")
    if not (0 <= box[0] <= box[2] <= 1 and 0 <= box[1] <= box[3] <= 1):
        raise ValueError(f"{name} must be normalized xyxy in [0,1]: {box}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="JSONL predictions")
    ap.add_argument("--output", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    records = []
    with open(args.predictions, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("image_id", "class", "gt", "pred"):
                if key not in row:
                    raise ValueError(f"line {line_no}: missing {key}")
            validate_box(row["gt"], "gt")
            validate_box(row["pred"], "pred")
            records.append(row)
    if not records:
        raise SystemExit("No prediction records found")

    by_image = defaultdict(list)
    classes = sorted({r["class"] for r in records})
    for r in records:
        by_image[r["image_id"]].append(r)

    def class_image_scores(image_ids, cls):
        vals = []
        for image_id in image_ids:
            rows = [r for r in by_image[image_id] if r["class"] == cls]
            if rows:
                vals.append(sum(iou(r["gt"], r["pred"]) for r in rows) / len(rows))
        return vals

    rng = random.Random(args.seed)
    image_ids = sorted(by_image)
    report = {"n_images": len(image_ids), "n_regions": len(records), "classes": {}}
    for cls in classes:
        values = class_image_scores(image_ids, cls)
        if not values:
            continue
        boot = []
        for _ in range(args.bootstrap):
            sample = [rng.choice(values) for _ in range(len(values))]
            boot.append(sum(sample) / len(sample))
        boot.sort()
        lo = boot[int(0.025 * (len(boot) - 1))]
        hi = boot[int(0.975 * (len(boot) - 1))]
        class_rows = [r for r in records if r["class"] == cls]
        report["classes"][cls] = {
            "n_images": len(values),
            "mean_iou": sum(values) / len(values),
            "bootstrap_95ci": [lo, hi],
            "mean_center_error": sum(center_error(r["gt"], r["pred"]) for r in class_rows) / len(class_rows),
            "recall_at_iou_0.5": sum(iou(r["gt"], r["pred"]) >= 0.5 for r in class_rows) / len(class_rows),
        }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
