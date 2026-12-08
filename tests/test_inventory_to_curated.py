import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import inventory_to_curated as itc  # noqa: E402


def _inventory(path):
    rows = [
        {"sample_id": "s1", "source_dataset": "x", "image_path": "a/1.jpg", "image_sha256": "h1", "width": 1, "height": 1,
         "rights_review_status": "pending", "annotation_status": "unannotated", "brand_id": "Brand1"},
        {"sample_id": "s2", "source_dataset": "x", "image_path": "a/2.jpg", "image_sha256": "h2", "width": 1, "height": 1,
         "rights_review_status": "pending", "annotation_status": "unannotated", "brand_id": "Brand2"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_skeleton_keeps_rows_and_blocks_identity_and_licence(tmp_path):
    inv = tmp_path / "inv.jsonl"
    _inventory(inv)
    out = tmp_path / "curated.csv"
    assert itc.convert(inv, out) == 2
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert all(r["product_id"] == "" and r["split_group"] == "" for r in rows)
    assert all(r["license_status"] == "not_cleared" for r in rows)


def test_preflight_rejects_the_skeleton(tmp_path):
    inv = tmp_path / "inv.jsonl"
    _inventory(inv)
    out = tmp_path / "curated.csv"
    itc.convert(inv, out)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "preflight.py"), "--manifest", str(out),
         "--image-root", str(tmp_path), "--require-annotations"],
        capture_output=True, text=True)
    assert result.returncode != 0
