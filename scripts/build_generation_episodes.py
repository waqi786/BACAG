#!/usr/bin/env python3
"""Turn a generation manifest into retrieval episodes for build_identity_retrieval_predictions.py.

Manifest CSV columns: query_id, cluster_id, method, generation_status, brand_crop, product_crop,
brand_relevant_ids, product_relevant_ids. ID lists are pipe-separated. Crops are paths relative to
the generated-output root. Gallery JSON files hold verified entries: [{"id": ..., "path": ...}, ...].
Rows with a missing crop are kept and marked, so failed generations stay in the denominator.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REQUIRED = {"query_id", "cluster_id", "method", "generation_status", "brand_crop", "product_crop",
            "brand_relevant_ids", "product_relevant_ids"}


def split_ids(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split("|") if item.strip()]


def build_episodes(manifest: Path, brand_gallery: list[dict], product_gallery: list[dict]) -> list[dict]:
    episodes = []
    seen = set()
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest missing columns: {sorted(missing)}")
        for row in reader:
            key = (row["query_id"], row["method"])
            if key in seen:
                raise ValueError(f"duplicate query/method in manifest: {key}")
            seen.add(key)
            brand_ids = split_ids(row["brand_relevant_ids"])
            product_ids = split_ids(row["product_relevant_ids"])
            if not brand_ids or not product_ids:
                raise ValueError(f"{key}: relevant identity IDs must be human-verified and non-empty")
            episodes.append({
                "query_id": row["query_id"],
                "cluster_id": row["cluster_id"],
                "method": row["method"],
                "generation_status": row["generation_status"],
                "brand_crop": row["brand_crop"] or None,
                "product_crop": row["product_crop"] or None,
                "brand_gallery": brand_gallery,
                "product_gallery": product_gallery,
                "brand_relevant_ids": brand_ids,
                "product_relevant_ids": product_ids,
            })
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--brand-gallery", required=True)
    parser.add_argument("--product-gallery", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    brand = json.loads(Path(args.brand_gallery).read_text(encoding="utf-8"))
    product = json.loads(Path(args.product_gallery).read_text(encoding="utf-8"))
    episodes = build_episodes(Path(args.manifest), brand, product)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes), encoding="utf-8")
    print(json.dumps({"episodes": len(episodes), "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
