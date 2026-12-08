#!/usr/bin/env python3
"""Generate human-review candidates for within-source-leaf product identity.

DINOv2 similarity is only a retrieval aid. It never assigns product IDs,
brand IDs, or split groups automatically.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_review_rows(path: str | Path, image_root: str | Path):
    root = Path(image_root).resolve()
    rows = []
    seen = set()
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for line_no, row in enumerate(csv.DictReader(stream), 2):
            image_id = (row.get("image_id") or "").strip()
            relative = (row.get("relative_path") or "").strip()
            leaf = (row.get("source_leaf_label") or "").strip()
            digest = (row.get("image_sha256") or "").strip()
            if not image_id or not relative or not leaf:
                raise ValueError(f"line {line_no}: image_id, relative_path, and source_leaf_label are required")
            if image_id in seen:
                raise ValueError(f"line {line_no}: duplicate image_id {image_id}")
            seen.add(image_id)
            # Prefer the exact case-sensitive ZIP member recorded by the
            # archive audit. The shortened relative_path may omit the
            # Advert_Gallery/ root directory.
            archive_member = (row.get("archive_member") or "").strip().replace("\\\\", "/")
            source_relative = archive_member or relative
            source_parts = Path(source_relative).parts
            if Path(source_relative).is_absolute() or any(part in {"..", ""} for part in source_parts):
                raise ValueError(f"line {line_no}: unsafe archive_member/relative_path")
            path_abs = (root / source_relative).resolve()
            if root != path_abs and root not in path_abs.parents:
                raise ValueError(f"line {line_no}: image path escapes the declared image root")
            if not path_abs.is_file():
                raise FileNotFoundError(
                    f"line {line_no}: missing image {path_abs}; "
                    "expected archive_member relative to --image-root"
                )
            if digest:
                import hashlib
                hasher = hashlib.sha256()
                with path_abs.open("rb") as image_stream:
                    for chunk in iter(lambda: image_stream.read(1024 * 1024), b""):
                        hasher.update(chunk)
                actual_digest = hasher.hexdigest()
                if actual_digest.lower() != digest.lower():
                    raise ValueError(
                        f"line {line_no}: SHA-256 mismatch for {source_relative}: "
                        f"expected {digest}, got {actual_digest}"
                    )
            rows.append({**row, "image_id": image_id, "relative_path": relative,
                         "source_leaf_label": leaf, "image_sha256": digest,
                         "_absolute_path": path_abs})
    if not rows:
        raise ValueError("identity review CSV is empty")
    return rows


def embed_images(rows, model_name="facebook/dinov2-base", batch_size=16, device="auto"):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")
    # Keep the transformer dependency lazy so pure ranking tests run in the
    # lightweight CI environment without downloading model packages/weights.
    from transformers import AutoImageProcessor, AutoModel
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    all_embeddings = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            images = []
            for row in batch_rows:
                with Image.open(row["_absolute_path"]) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device)
            features = model(**inputs).last_hidden_state[:, 0, :]
            features = F.normalize(features.float(), dim=-1)
            all_embeddings.append(features.cpu().numpy())
    return np.concatenate(all_embeddings, axis=0), device


def rank_candidate_pairs(rows, embeddings, top_k=10, min_similarity=None):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if len(rows) != len(embeddings):
        raise ValueError("row and embedding counts differ")
    by_leaf = defaultdict(list)
    for index, row in enumerate(rows):
        by_leaf[row["source_leaf_label"]].append(index)
    candidates = {}
    for leaf, indices in sorted(by_leaf.items()):
        if len(indices) < 2:
            continue
        matrix = embeddings[indices] @ embeddings[indices].T
        for local_i, global_i in enumerate(indices):
            order = np.argsort(-matrix[local_i])
            kept = 0
            for local_j in order:
                global_j = indices[int(local_j)]
                if global_i == global_j:
                    continue
                if rows[global_i].get("image_sha256") and (
                    rows[global_i].get("image_sha256") == rows[global_j].get("image_sha256")
                ):
                    continue
                score = float(matrix[local_i, local_j])
                if min_similarity is not None and score < min_similarity:
                    break
                a, b = sorted((global_i, global_j))
                key = (a, b)
                if key not in candidates or score > candidates[key]["dino_similarity"]:
                    candidates[key] = {"a": a, "b": b, "dino_similarity": score,
                                        "source_leaf_label": leaf}
                kept += 1
                if kept >= top_k:
                    break
    output = []
    for pair in sorted(candidates.values(), key=lambda x: (-x["dino_similarity"], x["a"], x["b"])):
        a, b = rows[pair["a"]], rows[pair["b"]]
        output.append({
            "image_id_a": a["image_id"],
            "relative_path_a": a["relative_path"],
            "sha256_a": a.get("image_sha256", ""),
            "image_id_b": b["image_id"],
            "relative_path_b": b["relative_path"],
            "sha256_b": b.get("image_sha256", ""),
            "source_leaf_label": pair["source_leaf_label"],
            "dino_similarity": f"{pair['dino_similarity']:.6f}",
            "reviewer_1_decision": "",
            "reviewer_1_id": "",
            "reviewer_2_decision": "",
            "reviewer_2_id": "",
            "adjudicated_decision": "",
            "adjudicator_id": "",
            "normalized_brand_id": "",
            "same_product_id": "",
            "campaign_or_near_duplicate_group_id": "",
            "evidence_reference": "",
            "review_notes": "",
        })
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review-csv", required=True, help="Output of build_madverse_identity_review.py")
    ap.add_argument("--image-root", required=True, help="Directory containing extracted ZIP; audited archive_member paths are resolved beneath it")
    ap.add_argument("--output", required=True, help="Human-review pair CSV; no image files are copied")
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--min-similarity", type=float, default=None)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()
    rows = load_review_rows(args.review_csv, args.image_root)
    embeddings, device = embed_images(rows, args.model, args.batch_size, args.device)
    candidates = rank_candidate_pairs(rows, embeddings, args.top_k, args.min_similarity)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[0]) if candidates else [
            "image_id_a", "relative_path_a", "sha256_a", "image_id_b", "relative_path_b",
            "sha256_b", "source_leaf_label", "dino_similarity",
            "reviewer_1_decision", "reviewer_1_id", "reviewer_2_decision", "reviewer_2_id",
            "adjudicated_decision", "adjudicator_id", "normalized_brand_id", "same_product_id",
            "campaign_or_near_duplicate_group_id", "evidence_reference", "review_notes",
        ])
        writer.writeheader()
        writer.writerows(candidates)
    summary = {
        "images_embedded": len(rows),
        "candidate_pairs": len(candidates),
        "model": args.model,
        "device": device,
        "top_k_per_image": args.top_k,
        "min_similarity": args.min_similarity,
        "automatic_identity_assignments": 0,
        "warning": "DINOv2 nearest-neighbour similarity is a human-review proposal only; it is not product identity ground truth.",
        "output": str(output),
    }
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
