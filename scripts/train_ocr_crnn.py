#!/usr/bin/env python3
"""Train the frozen CRNN used by the BACAG text term, on synthetic text crops.

Split by product so the held-out evaluation never sees a product seen in training.
Writes a checkpoint and a metrics JSON. The metrics are on synthetic text only.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ocr_crnn as oc  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout-every", type=int, default=4)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = oc.load_annotations(args.annotations)
    train_rows, val_rows = oc.split_by_product(rows, args.holdout_every)
    xtr, ttr = oc.build_crops(train_rows, args.image_root)
    xva, tva = oc.build_crops(val_rows, args.image_root)
    torch.manual_seed(args.seed)
    model = oc.CRNN(hidden=128).to(device)
    history = oc.train(model, xtr.to(device), ttr, steps=args.steps, lr=args.lr, batch_size=args.batch, seed=args.seed)
    model.eval()
    with torch.no_grad():
        preds = oc.decode_greedy(model(xva.to(device)).cpu())
    metrics = {
        "device": str(device),
        "train_crops": len(ttr),
        "heldout_crops": len(tva),
        "steps": args.steps,
        "first_loss": history[0],
        "final_loss_mean_last_100": sum(history[-100:]) / min(100, len(history)),
        "heldout_character_error_rate": oc.char_error_rate(preds, tva),
        "heldout_exact_match": sum(p == t for p, t in zip(preds, tva)) / max(len(tva), 1),
        "note": "synthetic procedural text only; not a measure of real brand typography",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
