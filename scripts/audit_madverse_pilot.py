#!/usr/bin/env python3
"""Audit the legacy MAdVerse annotation pilot without treating proposals as ground truth.

The JSON contains generic layout boxes and OCR proposals. This script reports
counts, confidence distribution, path availability, and geometry sanity only.
It does not infer semantic classes, brand truth, product identity, or licensing.
"""
from __future__ import annotations
import argparse, json, math, statistics
from collections import Counter
from pathlib import Path


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo))


def audit(data, repository_root):
    if not isinstance(data, dict):
        raise ValueError("Expected a brand-keyed JSON object")
    brand_counts = {}
    paths = []
    confidences = []
    layout_count = text_count = invalid_layout = invalid_text = 0
    missing_paths = []
    for brand, records in sorted(data.items()):
        if not isinstance(records, list):
            raise ValueError(f"Brand group {brand!r} must contain a list")
        brand_counts[brand] = len(records)
        for row in records:
            rel = str(row.get("path", "")).replace("\\", "/")
            paths.append(rel)
            if not rel or not (repository_root / rel).is_file():
                missing_paths.append(rel)
            boxes = row.get("layout_boxes", [])
            texts = row.get("text_regions", [])
            layout_count += len(boxes)
            text_count += len(texts)
            for box in boxes:
                vals = [box.get(k) for k in ("x", "y", "w", "h")]
                if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                    invalid_layout += 1
            for region in texts:
                vals = [region.get(k) for k in ("x", "y", "w", "h")]
                if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                    invalid_text += 1
                conf = region.get("confidence")
                if isinstance(conf, (int, float)) and math.isfinite(conf):
                    confidences.append(float(conf))
    n = len(confidences)
    report = {
        "audit_type": "legacy_madverse_annotation_pilot",
        "brand_groups": len(brand_counts),
        "images": sum(brand_counts.values()),
        "records_per_brand": brand_counts,
        "generic_layout_boxes": layout_count,
        "ocr_text_regions": text_count,
        "ocr_confidence": {
            "n": n,
            "mean": statistics.fmean(confidences) if n else None,
            "median": statistics.median(confidences) if n else None,
            "p10": percentile(confidences, 0.10),
            "p90": percentile(confidences, 0.90),
            "below_0_5": sum(v < 0.5 for v in confidences),
            "below_0_8": sum(v < 0.8 for v in confidences),
        },
        "source_paths": len(paths),
        "missing_source_images": len(missing_paths),
        "missing_source_paths": missing_paths,
        "duplicate_source_paths": [p for p, count in Counter(paths).items() if count > 1],
        "invalid_layout_box_geometry": invalid_layout,
        "invalid_ocr_box_geometry": invalid_text,
        "semantic_ground_truth_regions": 0,
        "stable_product_ids": 0,
        "claim_boundary": [
            "layout_boxes are generic proposals and are not semantic product/logo/headline/CTA labels",
            "OCR strings and confidence values are not human-verified transcription ground truth",
            "brand group names are inherited source metadata and need provenance verification",
            "no image-bound checks are possible while source images/dimensions are unavailable",
            "do not train or evaluate the semantic planner on this pilot as if it were verified labels",
        ],
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="bacag_workspace/data/annotations/madverse_brand_annotations.json")
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--output", default="artifacts/dataset_audit/madverse_pilot_audit.json")
    args = parser.parse_args()
    data = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    report = audit(data, Path(args.repository_root).resolve())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
