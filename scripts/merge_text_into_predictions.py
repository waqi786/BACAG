#!/usr/bin/env python3
"""Attach OCR hypotheses to retrieval predictions, producing evaluate_creatives.py input.

Retrieval rows and OCR rows are joined on (query_id, method). Every retrieval row is kept.
A retrieval row with no OCR rows gets no text field, so evaluate_creatives reports it as absent
rather than silently scoring it as correct.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def merge(predictions: list[dict], ocr_rows: list[dict]) -> list[dict]:
    by_key = defaultdict(dict)
    for row in ocr_rows:
        key = (str(row["query_id"]), str(row["method"]))
        field = str(row["field"])
        if field in by_key[key]:
            raise ValueError(f"duplicate OCR field {field} for {key}")
        by_key[key][field] = {"reference": row["reference"], "ocr": row["ocr"]}
    merged = []
    for item in predictions:
        out = dict(item)
        text = by_key.get((str(item["query_id"]), str(item["method"])))
        if text:
            out["text"] = text
        merged.append(out)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ocr", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    predictions = [json.loads(x) for x in Path(args.predictions).read_text(encoding="utf-8").splitlines() if x.strip()]
    ocr_rows = [json.loads(x) for x in Path(args.ocr).read_text(encoding="utf-8").splitlines() if x.strip()]
    merged = merge(predictions, ocr_rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged), encoding="utf-8")
    print(json.dumps({"rows": len(merged), "with_text": sum("text" in r for r in merged)}, indent=2))


if __name__ == "__main__":
    main()
