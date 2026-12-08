"""Turn an intake inventory (JSON Lines, from manifests/) into a curated manifest skeleton (CSV).

The skeleton keeps every row but leaves product_id and split_group empty, and sets license_status to
not_cleared. scripts/preflight.py therefore rejects it, which is the intended behaviour: a human must fill
the identity fields and the licence status before the data gate can pass.
"""
import argparse
import csv
import json
from pathlib import Path

COLUMNS = ["image_path", "brand_id", "product_id", "split_group", "source_dataset", "license_status", "annotation_status", "sample_id", "image_sha256"]


def convert(inventory: Path, output: Path) -> int:
    rows = []
    for line_no, line in enumerate(inventory.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        rows.append({
            "image_path": record["image_path"],
            "brand_id": record["brand_id"],
            "product_id": "",
            "split_group": "",
            "source_dataset": record["source_dataset"],
            "license_status": "not_cleared",
            "annotation_status": "unannotated",
            "sample_id": record["sample_id"],
            "image_sha256": record["image_sha256"],
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inventory", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args(argv)
    n = convert(a.inventory, a.output)
    print(f"wrote {n} rows to {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
