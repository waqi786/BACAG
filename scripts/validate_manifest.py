#!/usr/bin/env python3
"""Validate BACAG JSONL manifests and report provenance/rights gaps."""
import argparse, hashlib, json
from pathlib import Path

REQUIRED = ("sample_id", "source_dataset", "image_path", "image_sha256", "width", "height", "rights_review_status", "annotation_status")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--check-files", action="store_true")
    a = p.parse_args()
    errors, warnings, seen = [], [], set()
    rows = 0
    for line_no, line in enumerate(a.manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip(): continue
        rows += 1
        try: row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON: {exc}"); continue
        for key in REQUIRED:
            if row.get(key) in (None, ""): errors.append(f"line {line_no}: missing {key}")
        sample_id = row.get("sample_id")
        if sample_id in seen: errors.append(f"line {line_no}: duplicate sample_id {sample_id}")
        seen.add(sample_id)
        if row.get("rights_review_status") != "approved": warnings.append(f"line {line_no}: rights not approved")
        if row.get("annotation_status") not in {"verified", "adjudicated"}: warnings.append(f"line {line_no}: annotations not verified")
        if a.check_files and row.get("image_path"):
            image = Path(row["image_path"])
            if not image.exists(): errors.append(f"line {line_no}: missing image file {image}")
            else:
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                if digest != row.get("image_sha256"): errors.append(f"line {line_no}: SHA-256 mismatch for {image}")
    print(f"Rows: {rows}; errors: {len(errors)}; warnings: {len(warnings)}")
    for item in errors: print("ERROR:", item)
    for item in warnings[:100]: print("WARNING:", item)
    if errors: raise SystemExit(1)

if __name__ == "__main__": main()
