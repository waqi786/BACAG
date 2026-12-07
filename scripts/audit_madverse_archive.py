#!/usr/bin/env python3
"""Full metadata-to-image audit for the official MAdVerse Advert Gallery ZIP.

The archive is read in-place; no source images are extracted or redistributed.
The output contains metadata, dimensions, hashes, and audit status only.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def relative_gallery_path(value):
    normalized = str(value or "").replace("\\", "/")
    parts = [p for p in normalized.split("/") if p and p != "."]
    if "Advert_Gallery" in parts:
        parts = parts[parts.index("Advert_Gallery") + 1:]
    elif parts and parts[0] == "..":
        parts = parts[1:]
    return "/".join(parts).casefold()


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def audit_archive(archive_path, metadata_rows):
    metadata_index = defaultdict(list)
    for row in metadata_rows:
        metadata_index[relative_gallery_path(row.get("img_path"))].append(row)

    archive_index = defaultdict(list)
    non_image_files = []
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            rel = relative_gallery_path(info.filename)
            if Path(info.filename).suffix.lower() not in IMAGE_EXTS:
                non_image_files.append(info.filename)
                continue
            archive_index[rel].append(info.filename)

        rows = []
        for rel, meta_rows in sorted(metadata_index.items()):
            candidates = archive_index.get(rel, [])
            if len(meta_rows) > 1:
                status = "ambiguous_metadata"
            elif len(candidates) > 1:
                status = "ambiguous_archive"
            elif not candidates:
                status = "missing_archive"
            else:
                status = "verified"
            row = {
                "relative_path": rel,
                "metadata_path": meta_rows[0].get("img_path", "") if meta_rows else "",
                "archive_member": candidates[0] if len(candidates) == 1 else "",
                "brand": (meta_rows[0].get("hier_annot") or ["", "", ""])[-1] if meta_rows else "",
                "category": (meta_rows[0].get("hier_annot") or [""])[0] if meta_rows else "",
                "subcategory": (meta_rows[0].get("hier_annot") or ["", ""])[1] if meta_rows else "",
                "language": meta_rows[0].get("language", "") if meta_rows else "",
                "source_type": meta_rows[0].get("source", "") if meta_rows else "",
                "ad_type": meta_rows[0].get("ad_type", "") if meta_rows else "",
                "metadata_records_for_path": len(meta_rows),
                "archive_members_for_path": len(candidates),
                "status": status,
                "sha256": "",
                "width": "",
                "height": "",
                "format": "",
                "mode": "",
                "error": "",
            }
            if status == "verified":
                payload = archive.read(candidates[0])
                row["sha256"] = sha256(payload)
                try:
                    with Image.open(io.BytesIO(payload)) as im:
                        im.verify()
                    with Image.open(io.BytesIO(payload)) as im:
                        row["width"], row["height"] = im.size
                        row["format"], row["mode"] = im.format or "", im.mode
                except Exception as exc:
                    row["status"] = "corrupt_image"
                    row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)

        metadata_paths = set(metadata_index)
        archive_paths = set(archive_index)
        extra_archive = sorted(archive_paths - metadata_paths)
        duplicate_hashes = defaultdict(list)
        for row in rows:
            if row["status"] == "verified":
                duplicate_hashes[row["sha256"]].append(row["relative_path"])
        duplicate_groups = {h: paths for h, paths in duplicate_hashes.items() if len(paths) > 1}
        verified = [r for r in rows if r["status"] == "verified"]
        summary = {
            "audit": "MAdVerse Advert Gallery full archive",
            "metadata_records": len(metadata_rows),
            "unique_metadata_paths": len(metadata_index),
            "archive_image_members": sum(len(v) for v in archive_index.values()),
            "unique_archive_image_paths": len(archive_index),
            "verified_images": len(verified),
            "missing_archive_paths": sum(r["status"] == "missing_archive" for r in rows),
            "ambiguous_metadata_paths": sum(r["status"] == "ambiguous_metadata" for r in rows),
            "ambiguous_archive_paths": sum(r["status"] == "ambiguous_archive" for r in rows),
            "corrupt_images": sum(r["status"] == "corrupt_image" for r in rows),
            "extra_archive_paths_without_metadata": len(extra_archive),
            "non_image_archive_files": non_image_files,
            "unique_sha256_contents": len(duplicate_hashes),
            "exact_duplicate_content_groups": len(duplicate_groups),
            "exact_duplicate_files_beyond_first": sum(len(v) - 1 for v in duplicate_groups.values()),
            "duplicate_content_groups": duplicate_groups,
            "brand_record_counts": dict(Counter(r["brand"] for r in rows)),
            "category_record_counts": dict(Counter(r["category"] for r in rows)),
            "subcategory_record_counts": dict(Counter(r["subcategory"] for r in rows)),
            "language_record_counts": dict(Counter(r["language"] for r in rows)),
            "source_type_record_counts": dict(Counter(r["source_type"] for r in rows)),
            "ad_type_record_counts": dict(Counter(r["ad_type"] for r in rows)),
            "dimensions": {
                "min_width": min((int(r["width"]) for r in verified), default=None),
                "max_width": max((int(r["width"]) for r in verified), default=None),
                "min_height": min((int(r["height"]) for r in verified), default=None),
                "max_height": max((int(r["height"]) for r in verified), default=None),
            },
            "claim_boundary": [
                "this is a file integrity and metadata reconciliation audit, not semantic annotation validation",
                "brand labels are inherited from the official three-level source hierarchy",
                "no stable within-brand product IDs are inferred",
                "image checksums do not grant redistribution rights",
                "near-duplicate images are not detected by exact SHA-256 matching",
            ],
        }
        return summary, rows, extra_archive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--output-json", default="artifacts/madverse_archive_audit/summary.json")
    ap.add_argument("--output-csv", default="artifacts/madverse_archive_audit/image_manifest.csv")
    ap.add_argument("--output-extra", default="artifacts/madverse_archive_audit/archive_without_metadata.txt")
    args = ap.parse_args()
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    summary, rows, extra = audit_archive(args.archive, metadata)
    for target, content in (
        (args.output_json, json.dumps(summary, indent=2)),
        (args.output-extra, "\\n".join(extra) + ("\\n" if extra else "")),
    ):
        path = Path(target); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(content, encoding="utf-8")
    csv_path = Path(args.output_csv); csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["status"])
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    if any(r["status"] != "verified" for r in rows) or extra:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
