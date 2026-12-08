#!/usr/bin/env python3
"""Run a frozen OCR engine on rendered text regions and write OCR hypotheses as JSONL.

Manifest CSV columns: query_id, method, field, image_path, reference. image_path is relative to the
generated-output root. The engine is named on the command line and recorded in every output row.
OCR output is a hypothesis; the reference text comes from the curated copy, never from the OCR.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def easyocr_backend(languages: list[str]):
    import easyocr

    reader = easyocr.Reader(languages, gpu=_cuda_available())

    def run(path: Path) -> str:
        results = reader.readtext(str(path), detail=1, paragraph=False)
        ordered = sorted(results, key=lambda item: (min(p[1] for p in item[0]), min(p[0] for p in item[0])))
        return " ".join(text for _, text, _ in ordered).strip()

    return run


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def run_manifest(manifest: Path, image_root: Path, engine_name: str, recognise) -> list[dict]:
    rows = []
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        needed = {"query_id", "method", "field", "image_path", "reference"}
        missing = needed - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest missing columns: {sorted(missing)}")
        for item in reader:
            path = (image_root / item["image_path"]).resolve()
            if not path.is_relative_to(image_root.resolve()):
                raise ValueError(f"image path escapes image root: {item['image_path']}")
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append({
                "query_id": item["query_id"],
                "method": item["method"],
                "field": item["field"],
                "reference": item["reference"],
                "ocr": recognise(path),
                "ocr_engine": engine_name,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--languages", nargs="+", default=["en"])
    args = parser.parse_args()
    recognise = easyocr_backend(args.languages)
    rows = run_manifest(Path(args.manifest), Path(args.image_root), f"easyocr:{'+'.join(args.languages)}", recognise)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"ocr_rows": len(rows), "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
