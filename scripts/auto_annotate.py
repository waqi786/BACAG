#!/usr/bin/env python3
"""Generate machine-proposed semantic annotations for advertisements.

Every output region is marked verification "unverified" and every image lists no complete classes,
so nothing here counts as ground truth. The output is a starting point for review, and the strict
research gates in preflight.py and the planner reader keep rejecting it until people verify it.

Text regions come from an OCR detector (EasyOCR by default). Product regions come from OpenCV's
static saliency map, taking the largest salient component that does not sit on text.
Headline is the largest text box in the top half, call_to_action matches action phrases,
and the remaining text becomes body_copy.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ANNOTATOR_ID = "auto:easyocr+saliency-v1"
CTA_PATTERN = re.compile(r"\b(shop|buy|order|visit|call|now|click|download|book|subscribe|sign ?up|learn more)\b", re.I)


def to_normalised(box_px, width, height):
    x1, y1, x2, y2 = box_px
    return [round(max(0.0, min(1.0, x1 / width)), 4), round(max(0.0, min(1.0, y1 / height)), 4),
            round(max(0.0, min(1.0, x2 / width)), 4), round(max(0.0, min(1.0, y2 / height)), 4)]


def overlap_ratio(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area


def text_regions(detections, height):
    regions = []
    for box, text, _confidence in detections:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        regions.append({"box": (min(xs), min(ys), max(xs), max(ys)), "text": text.strip(), "top": min(ys) < height / 2})
    return [r for r in regions if r["text"]]


def classify_text(regions):
    out = []
    headline_idx = None
    best_area = -1
    for i, r in enumerate(regions):
        area = (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1])
        if r["top"] and area > best_area:
            best_area, headline_idx = area, i
    for i, r in enumerate(regions):
        if CTA_PATTERN.search(r["text"]):
            cls = "call_to_action"
        elif i == headline_idx:
            cls = "headline"
        else:
            cls = "body_copy"
        out.append({"class": cls, "box": r["box"], "text": r["text"]})
    return out


def product_box(saliency_map, text_boxes, width, height):
    import cv2
    import numpy as np

    scaled = (saliency_map * 255).astype("uint8")
    _, mask = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for box in text_boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 0.02 * width * height:
        return None
    x, y, w, h = cv2.boundingRect(biggest)
    return (x, y, x + w, y + h)


def annotate_image(image_path, image_relpath, detect_text, saliency_fn):
    from PIL import Image

    with Image.open(image_path) as im:
        width, height = im.size
    detections = detect_text(image_path)
    texts = text_regions(detections, height)
    classified = classify_text(texts)
    regions = []
    for index, item in enumerate(classified, 1):
        regions.append({"region_id": f"t{index}", "class": item["class"],
                        "bbox_xyxy_norm": to_normalised(item["box"], width, height),
                        "text": item["text"], "verification": "unverified"})
    box = saliency_fn(image_path, [c["box"] for c in classified]) if saliency_fn else None
    if box:
        regions.append({"region_id": "p1", "class": "product",
                        "bbox_xyxy_norm": to_normalised(box, width, height),
                        "text": None, "verification": "unverified"})
    return {"schema_version": "1.0", "image_id": Path(image_relpath).stem, "image_path": image_relpath,
            "image_width": width, "image_height": height, "annotator_id": ANNOTATOR_ID,
            "verification": "unverified", "complete_classes": [], "regions": regions}


def easyocr_detector(languages):
    import easyocr

    try:
        import torch
        gpu = torch.cuda.is_available()
    except ImportError:
        gpu = False
    reader = easyocr.Reader(languages, gpu=gpu)

    def detect(path):
        return reader.readtext(str(path), detail=1, paragraph=False)

    return detect


def opencv_saliency(image_path, text_boxes):
    import cv2
    import numpy as np

    image = cv2.imread(str(image_path))
    if image is None:
        return None
    saliency = cv2.saliency.StaticSaliencyFineGrained_create()
    ok, saliency_map = saliency.computeSaliency(image)
    if not ok:
        return None
    height, width = image.shape[:2]
    return product_box(saliency_map.astype(np.float32), text_boxes, width, height)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="CSV with an image_path column")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--languages", nargs="+", default=["en"])
    parser.add_argument("--no-saliency", action="store_true")
    args = parser.parse_args()
    root = Path(args.image_root)
    detect = easyocr_detector(args.languages)
    saliency = None if args.no_saliency else opencv_saliency
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(args.manifest).open(newline="", encoding="utf-8") as stream, out.open("w", encoding="utf-8") as sink:
        for row in csv.DictReader(stream):
            rel = row["image_path"]
            record = annotate_image(root / rel, rel, detect, saliency)
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    print(json.dumps({"annotated_images": count, "output": str(out), "verification": "unverified"}, indent=2))


if __name__ == "__main__":
    main()
