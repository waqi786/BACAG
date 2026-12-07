#!/usr/bin/env python3
"""Validate independent annotation passes and summarize inter-annotator agreement.

Agreement is computed only on classes both annotators explicitly marked complete.
A class absent from an annotation is treated as absent only when it is in
complete_classes. The tool does not decide which annotation is correct.
"""
from __future__ import annotations
import argparse, json, math
from collections import defaultdict
from pathlib import Path


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1) * max(0.0, y2-y1)
    aa = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    bb = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def validate_pass(row):
    required = ("review_id", "image_id", "annotator_id", "complete_classes", "regions")
    for key in required:
        if key not in row:
            raise ValueError(f"missing required field: {key}")
    if not all(isinstance(row[k], str) and row[k].strip() for k in ("review_id", "image_id", "annotator_id")):
        raise ValueError("review_id, image_id and annotator_id must be non-empty strings")
    allowed = {"product", "logo", "headline", "body_copy", "price", "call_to_action", "background"}
    complete = row["complete_classes"]
    if not isinstance(complete, list) or len(complete) != len(set(complete)) or set(complete)-allowed:
        raise ValueError("complete_classes must be a unique list of supported classes")
    seen_ids, seen_classes = set(), set()
    for region in row["regions"]:
        rid, cls, box = region.get("region_id"), region.get("class"), region.get("bbox_xyxy_norm")
        if not isinstance(rid, str) or not rid or rid in seen_ids:
            raise ValueError("blank or duplicate region_id")
        seen_ids.add(rid)
        if cls not in allowed or cls in seen_classes:
            raise ValueError("invalid or duplicate class in a single-box review pass")
        seen_classes.add(cls)
        if not isinstance(box, list) or len(box) != 4 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
            raise ValueError("bbox_xyxy_norm must contain four finite numbers")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("invalid normalized xyxy box")
        if cls not in complete:
            raise ValueError(f"annotated class {cls} must be included in complete_classes")
    return True


def summarize(rows):
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    class_stats = defaultdict(lambda: {"paired_images": 0, "presence_agreements": 0,
                                       "presence_disagreements": 0, "box_iou": [],
                                       "text_compared": 0, "text_exact_matches": 0})
    image_reports = []
    for image_id, passes in sorted(by_image.items()):
        annotators = [p["annotator_id"] for p in passes]
        if len(annotators) != len(set(annotators)):
            raise ValueError(f"duplicate annotator pass for image {image_id}")
        pair_reports = []
        for i in range(len(passes)):
            for j in range(i+1, len(passes)):
                a, b = passes[i], passes[j]
                comparable = sorted(set(a["complete_classes"]) & set(b["complete_classes"]))
                amap = {r["class"]: r for r in a["regions"]}
                bmap = {r["class"]: r for r in b["regions"]}
                metrics = {}
                for cls in comparable:
                    st = class_stats[cls]
                    st["paired_images"] += 1
                    ar, br = amap.get(cls), bmap.get(cls)
                    if (ar is None) == (br is None):
                        st["presence_agreements"] += 1
                    else:
                        st["presence_disagreements"] += 1
                    if ar and br:
                        overlap = box_iou(ar["bbox_xyxy_norm"], br["bbox_xyxy_norm"])
                        st["box_iou"].append(overlap)
                        ta, tb = ar.get("text"), br.get("text")
                        if ta is not None and tb is not None:
                            st["text_compared"] += 1
                            st["text_exact_matches"] += int(ta.strip() == tb.strip())
                        metrics[cls] = {"presence_agreement": True, "box_iou": overlap}
                    else:
                        metrics[cls] = {"presence_agreement": ar is None and br is None, "box_iou": None}
                pair_reports.append({"annotators": [a["annotator_id"], b["annotator_id"]],
                                     "comparable_classes": comparable, "class_metrics": metrics})
        image_reports.append({"image_id": image_id, "annotator_count": len(passes), "pairs": pair_reports})
    result = {}
    for cls, st in sorted(class_stats.items()):
        result[cls] = {
            "paired_image_class_cases": st["paired_images"],
            "presence_agreement_rate": st["presence_agreements"] / st["paired_images"] if st["paired_images"] else None,
            "presence_disagreements": st["presence_disagreements"],
            "mean_box_iou_when_both_present": sum(st["box_iou"]) / len(st["box_iou"]) if st["box_iou"] else None,
            "n_box_pairs": len(st["box_iou"]),
            "text_exact_match_rate": st["text_exact_matches"] / st["text_compared"] if st["text_compared"] else None,
            "n_text_pairs": st["text_compared"],
        }
    return {"n_review_passes": len(rows), "n_images": len(by_image),
            "images_with_multiple_annotators": sum(len(v) >= 2 for v in by_image.values()),
            "class_agreement": result, "per_image": image_reports}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", required=True, help="Independent annotation review JSONL")
    ap.add_argument("--output", required=True)
    ap.add_argument("--require-double", action="store_true", help="Fail if any image has fewer than two annotators")
    args = ap.parse_args()
    rows = []
    for line_no, line in enumerate(Path(args.reviews).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line); validate_pass(row); rows.append(row)
        except Exception as exc:
            raise SystemExit(f"line {line_no}: {exc}")
    if not rows:
        raise SystemExit("No review passes found")
    report = summarize(rows)
    if args.require_double and report["images_with_multiple_annotators"] != report["n_images"]:
        raise SystemExit("Double annotation requirement not met for every image")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
