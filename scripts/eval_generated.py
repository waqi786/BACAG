import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ad_metrics as am  # noqa: E402
import ocr_crnn as oc  # noqa: E402

TEST_SPLITS = ("test_product_disjoint", "test_heldout_brand")


def score_text(recognised, reference):
    return {"exact": float(recognised == reference), "cer": oc.char_error_rate([recognised], [reference]),
            "wer": am.wer(reference, recognised)}


def aggregate(records):
    by_split = defaultdict(list)
    for r in records:
        by_split[r["split"]].append(r)
    report = {}
    for split, rs in by_split.items():
        total = len(rs)
        failed = [r for r in rs if r["status"] != "ok"]
        ok = [r for r in rs if r["status"] == "ok"]
        text = [t for r in ok for t in r["text"].values()]
        report[split] = {
            "samples": total,
            "generation_failed": len(failed),
            "failure_rate": len(failed) / total if total else 0.0,
            "exact_match": sum(t["exact"] for t in text) / len(text) if text else None,
            "cer": sum(t["cer"] for t in text) / len(text) if text else None,
            "wer": sum(t["wer"] for t in text) / len(text) if text else None,
        }
    return report


def read_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score generated ads on test splits: text (OCR CER, WER, exact) with failed generations counted.")
    ap.add_argument("--annotations", type=Path, required=True, help="split annotations JSONL (has split field)")
    ap.add_argument("--generated-dir", type=Path, required=True, help="generated PNGs named <sample_id>.png")
    ap.add_argument("--ocr-checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)

    import numpy as np
    import torch
    from PIL import Image

    model = oc.CRNN(hidden=128)
    model.load_state_dict(torch.load(args.ocr_checkpoint, map_location="cpu"))
    model.eval()

    records = []
    for row in read_rows(args.annotations):
        if row.get("split") not in TEST_SPLITS:
            continue
        path = args.generated_dir / f"{row['sample_id']}.png"
        base = {"sample_id": row["sample_id"], "split": row["split"], "brand_id": row["brand_id"], "product_id": row["product_id"]}
        if not path.exists():
            records.append(dict(base, status="generation_failed", reason="no generated image", text={}))
            continue
        img = Image.open(path).convert("RGB").resize((oc.CROP_W * 8, oc.CROP_W * 8))
        x = torch.tensor(np.array(img)).permute(2, 0, 1)[None].float() / 255.0
        x = x.mean(dim=1, keepdim=True)
        items = [(row["boxes_px"][c], row["texts"][c]) for c in oc.TEXT_CLASSES if c in row.get("texts", {})]
        if not items:
            records.append(dict(base, status="no_text_items", text={}))
            continue
        crops = oc.crop_differentiable(x.expand(len(items), -1, -1, -1), [b for b, _ in items], canvas=1024)
        with torch.no_grad():
            preds = oc.decode_greedy(model(crops))
        text = {cls: score_text(pred, ref) for (box, ref), pred, cls in zip(items, preds, [c for c in oc.TEXT_CLASSES if c in row.get("texts", {})])}
        records.append(dict(base, status="ok", text=text))

    report = aggregate(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": report, "records": records}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
