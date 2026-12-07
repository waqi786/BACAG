#!/usr/bin/env python3
"""Reconcile legacy MAdVerse pilot filenames against a locally extracted archive.

Matching is by exact basename only and is explicitly provisional. Ambiguous
matches are never selected automatically. Brand group names are inherited
from the legacy JSON and are not independently verified here.
"""
from __future__ import annotations
import argparse, csv, hashlib, shutil
from collections import defaultdict
from pathlib import Path
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_images(root):
    index = defaultdict(list)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            index[path.name.casefold()].append(path)
    return index


def reconcile(data, image_root):
    index = index_images(image_root)
    rows = []
    for brand, records in sorted(data.items()):
        for record in records:
            source_path = str(record.get("path", "")).replace("\\", "/")
            basename = Path(source_path).name.casefold()
            candidates = index.get(basename, [])
            selected = candidates[0] if len(candidates) == 1 else None
            status = "unique_basename_match" if selected else (
                "ambiguous_basename" if candidates else "missing"
            )
            width = height = digest = ""
            if selected:
                with Image.open(selected) as image:
                    width, height = image.size
                    image.verify()
                digest = sha256(selected)
            rows.append({
                "brand_group_from_source_json": brand,
                "source_path_from_pilot": source_path,
                "basename": Path(source_path).name,
                "candidate_count": len(candidates),
                "match_status": status,
                "matched_image_path": selected.relative_to(image_root).as_posix() if selected else "",
                "image_sha256": digest,
                "width": width,
                "height": height,
                "brand_identity_status": "inherited_unverified",
                "product_id": "",
                "semantic_annotation_status": "unverified",
                "candidate_paths": "|".join(p.relative_to(image_root).as_posix() for p in candidates),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="bacag_workspace/data/annotations/madverse_brand_annotations.json")
    parser.add_argument("--image-root", required=True, help="Extracted MAdVerse image archive root")
    parser.add_argument("--output", default="artifacts/dataset_audit/madverse_pilot_reconciliation.csv")
    parser.add_argument("--copy-unique-to", default=None, help="Optional local destination for unique matches; never writes to Git automatically")
    args = parser.parse_args()
    root = Path(args.image_root).resolve()
    if not root.is_dir():
        raise SystemExit(f"Image root not found: {root}")
    import json
    data = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    rows = reconcile(data, root)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["match_status"])
        writer.writeheader()
        writer.writerows(rows)
    copied = 0
    if args.copy_unique_to:
        destination = Path(args.copy_unique_to)
        for row in rows:
            if row["match_status"] != "unique_basename_match":
                continue
            source = root / row["matched_image_path"]
            target = destination / row["brand_group_from_source_json"] / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied += 1
    counts = {}
    for row in rows:
        counts[row["match_status"]] = counts.get(row["match_status"], 0) + 1
    print({"records": len(rows), "status_counts": counts, "copied_local_only": copied, "manifest": str(out)})
    print("Basename matches do not establish brand/product identity, source rights, or semantic labels.")


if __name__ == "__main__":
    main()
