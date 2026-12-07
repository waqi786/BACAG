#!/usr/bin/env python3
"""Verify legacy MAdVerse pilot image bytes inside the official archive (v1.1).

The default mode only audits image bytes and writes a provenance manifest.
Use --extract-dir for a local research workspace; never commit extracted
third-party ad images to GitHub.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, zipfile
from collections import defaultdict
from pathlib import Path
from PIL import Image


def norm_path(value):
    return str(value or "").replace("\\", "/").lstrip("./")


def basename(value):
    return norm_path(value).rsplit("/", 1)[-1].casefold()


def comparable_source_path(value):
    """Normalize metadata/archive paths to their Advert_Gallery-relative suffix."""
    parts = [part for part in norm_path(value).split("/") if part]
    for marker in ("Advert_Gallery",):
        if marker in parts:
            return "/".join(parts[parts.index(marker):]).casefold()
    return "/".join(parts).casefold()


def verify_archive(archive_path, metadata_rows, pilot, extract_dir=None):
    index = defaultdict(list)
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if not info.is_dir():
                index[basename(info.filename)].append(info.filename)
        metadata_index = defaultdict(list)
        for row in metadata_rows:
            metadata_index[basename(row.get("img_path"))].append(row)
        results = []
        for group, records in sorted(pilot.items()):
            for record in records:
                source_path = record.get("path", "")
                name = basename(source_path)
                meta_matches = metadata_index.get(name, [])
                archive_matches = index.get(name, [])
                metadata = meta_matches[0] if len(meta_matches) == 1 else {}
                archive_member = archive_matches[0] if len(archive_matches) == 1 else ""
                status = (
                    "ambiguous_metadata" if len(meta_matches) > 1 else
                    "ambiguous_archive" if len(archive_matches) > 1 else
                    "missing_metadata" if not meta_matches else
                    "missing_archive" if not archive_matches else
                    "path_mismatch" if comparable_source_path(meta_matches[0].get("img_path")) != comparable_source_path(archive_matches[0]) else
                    "verified"
                )
                digest = ""
                width = height = ""
                extracted_path = ""
                if status == "verified":
                    payload = archive.read(archive_member)
                    digest = hashlib.sha256(payload).hexdigest()
                    with Image.open(io.BytesIO(payload)) as image:
                        image.verify()
                    with Image.open(io.BytesIO(payload)) as image:
                        width, height = image.size
                    if extract_dir:
                        destination = Path(extract_dir) / group / Path(name).name
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(payload)
                        extracted_path = str(destination)
                hierarchy = metadata.get("hier_annot", [])
                leaf = hierarchy[-1] if hierarchy else ""
                results.append({
                    "legacy_group": group,
                    "legacy_path": source_path,
                    "metadata_path": metadata.get("img_path", ""),
                    "archive_member": archive_member,
                    "metadata_match_count": len(meta_matches),
                    "archive_match_count": len(archive_matches),
                    "leaf_label": leaf,
                    "leaf_label_matches_group": leaf.casefold() == group.casefold() if leaf else False,
                    "language": metadata.get("language", ""),
                    "source_type": metadata.get("source", ""),
                    "ad_type": metadata.get("ad_type", ""),
                    "status": status,
                    "sha256": digest,
                    "width": width,
                    "height": height,
                    "extracted_path": extracted_path,
                    "product_id": "",
                })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--adgal-metadata", required=True)
    parser.add_argument("--pilot-annotations", default="bacag_workspace/data/annotations/madverse_brand_annotations.json")
    parser.add_argument("--output-json", default="artifacts/madverse_pilot_image_verification.json")
    parser.add_argument("--output-csv", default="artifacts/madverse_pilot_image_verification.csv")
    parser.add_argument("--extract-dir", default=None)
    args = parser.parse_args()
    metadata = json.loads(Path(args.adgal_metadata).read_text(encoding="utf-8"))
    pilot = json.loads(Path(args.pilot_annotations).read_text(encoding="utf-8"))
    rows = verify_archive(args.archive, metadata, pilot, args.extract_dir)
    statuses = defaultdict(int)
    for row in rows:
        statuses[row["status"]] += 1
    report = {
        "archive": str(args.archive),
        "pilot_records": len(rows),
        "status_counts": dict(statuses),
        "verified_images": sum(row["status"] == "verified" for row in rows),
        "leaf_label_matches": sum(row["leaf_label_matches_group"] for row in rows),
        "all_verified_images_have_sha256": all(bool(row["sha256"]) for row in rows if row["status"] == "verified"),
        "product_ids_available": False,
        "extracted_to": args.extract_dir,
        "claim_boundary": [
            "image bytes are checked against the official archive and SHA-256 hashed",
            "archive member paths must match metadata paths after Advert_Gallery-root normalization",
            "source hierarchy metadata does not provide stable within-brand product IDs",
            "verified source images are not automatically semantic ground truth",
            "original image-source terms still apply; do not redistribute or commit images without permission",
        ],
    }
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["status"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))
    if any(row["status"] != "verified" for row in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
