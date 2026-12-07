#!/usr/bin/env python3
"""Validate BACAG JSONL semantic annotations and image/box consistency."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from PIL import Image

CLASSES = {"product", "logo", "headline", "body_copy", "price", "call_to_action", "background", "other"}
PRESENCE_CLASSES = CLASSES - {"other"}
TOP_LEVEL_VERIFICATION = {"unverified", "single_annotator", "double_annotator_agreement", "adjudicated"}
REGION_VERIFICATION = {"unverified", "single_annotator", "double_annotated", "double_annotator_agreement", "adjudicated"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True, help="JSONL, one image annotation per line")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    root = Path(args.dataset_root)
    errors = []
    seen = set()
    n_images = n_regions = 0
    for line_no, line in enumerate(Path(args.annotations).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except Exception as exc:
            errors.append({"line": line_no, "error": f"invalid_json:{exc}"})
            continue
        n_images += 1
        required = ["schema_version", "image_id", "image_path", "image_width",
                    "image_height", "annotator_id", "verification", "regions"]
        for key in required:
            if key not in item:
                errors.append({"line": line_no, "error": f"missing:{key}"})
        if item.get("schema_version") != "1.0":
            errors.append({"line": line_no, "error": "unsupported_schema_version"})
        if item.get("verification") not in TOP_LEVEL_VERIFICATION:
            errors.append({"line": line_no, "error": "invalid_top_level_verification"})
        complete = item.get("complete_classes", [])
        if not isinstance(complete, list) or len(complete) != len(set(complete)):
            errors.append({"line": line_no, "error": "complete_classes_must_be_a_unique_list"})
            complete = []
        unknown_complete = set(complete) - PRESENCE_CLASSES
        if unknown_complete:
            errors.append({"line": line_no, "error": f"invalid_complete_classes:{sorted(unknown_complete)}"})
        image_id = item.get("image_id")
        if not isinstance(image_id, str) or not image_id:
            errors.append({"line": line_no, "error": "blank_image_id"})
        elif image_id in seen:
            errors.append({"line": line_no, "error": f"duplicate_image_id:{image_id}"})
        else:
            seen.add(image_id)
        image_path = item.get("image_path")
        if not isinstance(image_path, str) or not image_path:
            errors.append({"line": line_no, "error": "blank_image_path"})
        else:
            try:
                with Image.open(root / image_path) as im:
                    size = im.size
                if list(size) != [item.get("image_width"), item.get("image_height")]:
                    errors.append({"line": line_no, "error": f"dimension_mismatch:{size}"})
            except Exception as exc:
                errors.append({"line": line_no, "error": f"image_unreadable:{exc}"})
        regions = item.get("regions", [])
        if not isinstance(regions, list):
            errors.append({"line": line_no, "error": "regions_must_be_a_list"})
            continue
        seen_region_ids = set()
        seen_classes = set()
        for ri, region in enumerate(regions):
            n_regions += 1
            if not isinstance(region, dict):
                errors.append({"line": line_no, "region": ri, "error": "region_must_be_an_object"})
                continue
            region_id = region.get("region_id")
            if not isinstance(region_id, str) or not region_id or region_id in seen_region_ids:
                errors.append({"line": line_no, "region": ri, "error": "blank_or_duplicate_region_id"})
            seen_region_ids.add(region_id)
            cls = region.get("class")
            if cls not in CLASSES:
                errors.append({"line": line_no, "region": ri, "error": "invalid_class"})
            elif cls != "other" and cls not in complete:
                errors.append({"line": line_no, "region": ri, "error": f"region_class_not_marked_complete:{cls}"})
            elif cls in seen_classes:
                errors.append({"line": line_no, "region": ri, "error": f"multiple_instances_for_single_box_planner:{cls}"})
            seen_classes.add(cls)
            if region.get("verification") not in REGION_VERIFICATION:
                errors.append({"line": line_no, "region": ri, "error": "invalid_region_verification"})
            if region.get("text_source") not in (None, "human", "ocr_unverified", "not_applicable"):
                errors.append({"line": line_no, "region": ri, "error": "invalid_text_source"})
            confidence = region.get("confidence")
            if confidence is not None and (not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1):
                errors.append({"line": line_no, "region": ri, "error": "confidence_must_be_in_0_1"})
            box = region.get("bbox_xyxy_norm")
            if not isinstance(box, list) or len(box) != 4 or any(not isinstance(v, (int, float)) for v in box):
                errors.append({"line": line_no, "region": ri, "error": "bbox_must_be_four_numbers"})
                continue
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                errors.append({"line": line_no, "region": ri, "error": f"invalid_normalized_xyxy:{box}"})
    report = {"images": n_images, "regions": n_regions, "errors": errors, "valid": not errors}
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "errors"} |
                     {"n_errors": len(errors), "report": str(out)}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
