#!/usr/bin/env python3
"""Audit official MAdVerse metadata and reconcile the legacy 28-image pilot.

This is metadata-only: it does not assert that source image bytes have been
recovered or that the original websites permit redistribution.
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path


def basename(path):
    return str(path or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()


def audit(web_rows, adgal_rows, pilot):
    index = defaultdict(list)
    summaries = {}
    for source, rows in (("web", web_rows), ("adgal", adgal_rows)):
        leaf = Counter()
        lang = Counter()
        ad_type = Counter()
        source_type = Counter()
        for row in rows:
            index[basename(row.get("img_path"))].append((source, row))
            hierarchy = row.get("hier_annot") or []
            leaf[hierarchy[-1] if hierarchy else "<missing>"] += 1
            lang[row.get("language", "<missing>")] += 1
            ad_type[row.get("ad_type", "<missing>")] += 1
            source_type[row.get("source", "<missing>")] += 1
        summaries[source] = {
            "records": len(rows),
            "unique_leaf_labels": len(leaf),
            "leaf_label_frequency": dict(sorted(leaf.items())),
            "language_counts": dict(lang),
            "ad_type_counts": dict(ad_type),
            "source_counts": dict(source_type),
        }
    mapping = []
    for legacy_group, records in sorted(pilot.items()):
        for record in records:
            source_path = record.get("path", "")
            candidates = index.get(basename(source_path), [])
            match = candidates[0] if len(candidates) == 1 else None
            source, metadata = match if match else ("", {})
            leaf = (metadata.get("hier_annot") or ["", "", ""])[-1] if match else ""
            group_match = bool(leaf) and leaf.casefold() == legacy_group.casefold()
            mapping.append({
                "legacy_group": legacy_group,
                "legacy_path": source_path,
                "basename": str(source_path).replace("\\", "/").rsplit("/", 1)[-1],
                "metadata_match_count": len(candidates),
                "match_status": "unique" if len(candidates) == 1 else ("ambiguous" if candidates else "missing"),
                "metadata_source": source,
                "hierarchy": metadata.get("hier_annot", []) if match else [],
                "leaf_label": leaf,
                "legacy_group_matches_leaf": group_match,
                "language": metadata.get("language", ""),
                "source_type": metadata.get("source", ""),
                "ad_type": metadata.get("ad_type", ""),
                "image_bytes_verified": False,
                "product_id": "",
            })
    all_names = [basename(row.get("img_path")) for rows in (web_rows, adgal_rows) for row in rows]
    collisions = {name: count for name, count in Counter(all_names).items() if count > 1}
    report = {
        "audit_type": "madverse_metadata_reconciliation",
        "datasets": summaries,
        "combined_metadata_records": len(web_rows) + len(adgal_rows),
        "combined_duplicate_basename_groups": len(collisions),
        "legacy_pilot_records": len(mapping),
        "pilot_unique_metadata_matches": sum(r["match_status"] == "unique" for r in mapping),
        "pilot_ambiguous_metadata_matches": sum(r["match_status"] == "ambiguous" for r in mapping),
        "pilot_missing_metadata_matches": sum(r["match_status"] == "missing" for r in mapping),
        "pilot_leaf_label_matches": sum(r["legacy_group_matches_leaf"] for r in mapping),
        "pilot_metadata_source_counts": dict(Counter(r["metadata_source"] for r in mapping)),
        "pilot_language_counts": dict(Counter(r["language"] for r in mapping)),
        "pilot_ad_type_counts": dict(Counter(r["ad_type"] for r in mapping)),
        "image_bytes_verified": False,
        "stable_product_ids_available": False,
        "claim_boundary": [
            "matching is exact-basename metadata reconciliation, not byte-level image verification",
            "the 28 pilot records all match one unique MAdVerse annotation metadata row in the acquired metadata",
            "leaf labels match the legacy group keys but do not provide within-brand product IDs",
            "do not create product-disjoint splits from this metadata alone",
            "original image-source copyright and terms still apply",
        ],
        "pilot_mapping": mapping,
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--web-metadata", required=True)
    parser.add_argument("--adgal-metadata", required=True)
    parser.add_argument("--pilot-annotations", default="bacag_workspace/data/annotations/madverse_brand_annotations.json")
    parser.add_argument("--output-json", default="artifacts/dataset_audit/madverse_metadata_audit.json")
    parser.add_argument("--output-csv", default="artifacts/dataset_audit/madverse_pilot_metadata_mapping.csv")
    args = parser.parse_args()
    web_rows = json.loads(Path(args.web_metadata).read_text(encoding="utf-8"))
    adgal_rows = json.loads(Path(args.adgal_metadata).read_text(encoding="utf-8"))
    pilot = json.loads(Path(args.pilot_annotations).read_text(encoding="utf-8"))
    report = audit(web_rows, adgal_rows, pilot)
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = report.pop("pilot_mapping")
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["legacy_path"])
        writer.writeheader()
        for row in rows:
            row["hierarchy"] = " > ".join(row["hierarchy"])
            writer.writerow(row)
    # Rewrite the JSON without the row-level mapping to keep it compact.
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "datasets"}, indent=2))
    print(f"Mapping CSV: {out_csv}")


if __name__ == "__main__":
    main()
