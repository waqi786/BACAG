#!/usr/bin/env python3
"""Class-wise semantic layout evaluation with image-, brand-, or product-cluster bootstrap."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_CLASSES = (
    "product", "logo", "headline", "body_copy", "price",
    "call_to_action", "background",
)
CLUSTER_FIELDS = {"image": "image_id", "brand": "brand_id", "product": "product_id"}


def iou(a, b):
    if a is None or b is None:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def center_error(a, b):
    if a is None or b is None:
        return math.sqrt(2.0)
    return math.dist(
        ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2),
        ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
    )


def validate_box(box, name):
    if box is None:
        return
    if not isinstance(box, list) or len(box) != 4 or any(
        not isinstance(v, (int, float)) for v in box
    ):
        raise ValueError(f"{name} must be null or four numeric xyxy values")
    if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError(f"{name} must be a non-empty normalized xyxy box: {box}")


def _metrics(rows, threshold, iou_threshold):
    tp = fp = fn = 0
    matched_ious = []
    center_errors = []
    for row in rows:
        gt = row["gt"]
        predicted_present = row["presence_score"] >= threshold
        predicted_box = row["pred"] if predicted_present else None
        overlap = iou(gt, predicted_box)
        if gt is not None and predicted_present and predicted_box is not None and overlap >= iou_threshold:
            tp += 1
            matched_ious.append(overlap)
            center_errors.append(center_error(gt, predicted_box))
        else:
            if predicted_present:
                fp += 1
            if gt is not None:
                fn += 1
                matched_ious.append(0.0)
                center_errors.append(center_error(gt, None))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou_on_gt": sum(matched_ious) / len(matched_ious) if matched_ious else None,
        "mean_center_error_on_gt": sum(center_errors) / len(center_errors) if center_errors else None,
        "tp": tp, "fp": fp, "fn": fn, "n_gt": tp + fn,
    }



def per_image_metric_rows(records, threshold=0.5, iou_threshold=0.5,
                          cluster_field="image_id", method="unspecified"):
    """Export per-image macro/class metrics for paired cluster-aware tests."""
    by_image=defaultdict(list)
    for row in records:
        by_image[str(row["image_id"])].append(row)
    output=[]
    for image_id,rows in sorted(by_image.items()):
        clusters={str(r[cluster_field]) for r in rows if cluster_field in r and str(r[cluster_field]).strip()}
        if len(clusters)!=1:
            raise ValueError(f"image {image_id}: expected exactly one {cluster_field}, got {clusters}")
        by_class=defaultdict(list)
        for row in rows: by_class[row["class"]].append(row)
        class_results={cls:_metrics(items,threshold,iou_threshold) for cls,items in by_class.items()}
        f1_values=[m["f1"] for m in class_results.values()]
        iou_values=[m["mean_iou_on_gt"] for m in class_results.values() if m["mean_iou_on_gt"] is not None]
        center_values=[m["mean_center_error_on_gt"] for m in class_results.values() if m["mean_center_error_on_gt"] is not None]
        values={
            "layout_macro_f1":sum(f1_values)/len(f1_values) if f1_values else None,
            "layout_macro_mean_iou_on_gt":sum(iou_values)/len(iou_values) if iou_values else None,
            "layout_macro_mean_center_error_on_gt":sum(center_values)/len(center_values) if center_values else None,
        }
        for name,value in values.items():
            if value is not None:
                output.append({"query_id":image_id,"cluster_id":next(iter(clusters)),
                    "method":method,"metric":name,"value":value})
        for cls,metrics in class_results.items():
            for name in ("f1","mean_iou_on_gt"):
                value=metrics[name]
                if value is not None:
                    output.append({"query_id":image_id,"cluster_id":next(iter(clusters)),
                        "method":method,"metric":f"layout_{cls}_{name}","value":value})
    return output

def evaluate(records, bootstrap=2000, seed=2026, threshold=0.5,
             iou_threshold=0.5, bootstrap_unit="image"):
    if bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates for interval estimation")
    if not 0 <= threshold <= 1 or not 0 <= iou_threshold <= 1:
        raise ValueError("presence and IoU thresholds must be in [0,1]")
    if bootstrap_unit not in CLUSTER_FIELDS:
        raise ValueError(f"bootstrap_unit must be one of {tuple(CLUSTER_FIELDS)}")
    cluster_field = CLUSTER_FIELDS[bootstrap_unit]
    by_class = defaultdict(list)
    seen = set()
    clusters = set()
    for row in records:
        if row["class"] not in DEFAULT_CLASSES:
            raise ValueError(f"unknown semantic class: {row['class']}")
        key = (row["image_id"], row["class"])
        if key in seen:
            raise ValueError(f"duplicate image/class record: {key}")
        seen.add(key)
        if cluster_field not in row or not str(row[cluster_field]).strip():
            raise ValueError(
                f"bootstrap_unit={bootstrap_unit} requires non-empty {cluster_field} in every prediction"
            )
        clusters.add(str(row[cluster_field]))
        by_class[row["class"]].append(row)
    if len(clusters) < 2:
        raise ValueError(
            f"At least two independent {bootstrap_unit} clusters are required for bootstrap CIs"
        )

    rng = random.Random(seed)
    report = {
        "n_images": len({r["image_id"] for r in records}),
        "n_clusters": len(clusters),
        "bootstrap_unit": bootstrap_unit,
        "n_image_class_records": len(records),
        "presence_threshold": threshold,
        "iou_threshold": iou_threshold,
        "bootstrap_replicates": bootstrap,
        "classes": {},
    }
    macro_values = defaultdict(list)
    for cls, rows in sorted(by_class.items()):
        point = _metrics(rows, threshold, iou_threshold)
        by_cluster = defaultdict(list)
        for row in rows:
            by_cluster[str(row[cluster_field])].append(row)
        available = sorted(by_cluster)
        samples = {
            key: [] for key in (
                "precision", "recall", "f1",
                "mean_iou_on_gt", "mean_center_error_on_gt",
            )
        }
        for _ in range(bootstrap):
            picked = [rng.choice(available) for _ in range(len(available))]
            sample_rows = [r for cluster in picked for r in by_cluster[cluster]]
            metrics = _metrics(sample_rows, threshold, iou_threshold)
            for key in samples:
                if metrics[key] is not None:
                    samples[key].append(metrics[key])
        intervals = {}
        for key, values in samples.items():
            values.sort()
            if not values:
                intervals[key] = None
                continue
            lo = values[int(0.025 * (len(values) - 1))]
            hi = values[int(0.975 * (len(values) - 1))]
            intervals[key] = [lo, hi]
        for key, value in point.items():
            if key in {"precision", "recall", "f1", "mean_iou_on_gt", "mean_center_error_on_gt"} and value is not None:
                macro_values[key].append(value)
        report["classes"][cls] = {
            **point, "bootstrap_95ci": intervals,
            "n_images": len({r["image_id"] for r in rows}),
            "n_clusters": len(available),
        }
    report["macro_mean"] = {
        key: (sum(values) / len(values) if values else None)
        for key, values in macro_values.items()
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument("--iou-threshold", type=float, default=0.5)
    ap.add_argument(
        "--bootstrap-unit", choices=tuple(CLUSTER_FIELDS), default="image",
        help="Resampling unit; use brand for unseen-brand claims and product for product-level claims.",
    )
    ap.add_argument("--per-query-output", default=None,
        help="Optional JSONL long-form per-image metrics for paired comparison.")
    ap.add_argument("--method", default="unspecified",
        help="Method identifier used in --per-query-output.")
    args = ap.parse_args()
    records = []
    with open(args.predictions, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("image_id", "class", "gt", "pred", "presence_score"):
                if key not in row:
                    raise ValueError(f"line {line_no}: missing {key}")
            validate_box(row["gt"], "gt")
            validate_box(row["pred"], "pred")
            score = row["presence_score"]
            if not isinstance(score, (int, float)) or not 0 <= score <= 1:
                raise ValueError(f"line {line_no}: presence_score must be in [0,1]")
            records.append(row)
    if not records:
        raise SystemExit("No prediction records found")
    report = evaluate(
        records, args.bootstrap, args.seed, args.presence_threshold,
        args.iou_threshold, args.bootstrap_unit,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.per_query_output:
        cluster_field=CLUSTER_FIELDS[args.bootstrap_unit]
        paired=per_image_metric_rows(records,args.presence_threshold,args.iou_threshold,
                                     cluster_field,args.method)
        destination=Path(args.per_query_output); destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text("".join(json.dumps(x)+"\\n" for x in paired),encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
