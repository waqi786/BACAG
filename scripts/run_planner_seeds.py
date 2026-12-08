#!/usr/bin/env python3
"""Run semantic planner seeds against identical, precomputed data/split manifests."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for name in ("train-annotations","val-annotations","train-triplets","val-triplets","image-root","output"):
        ap.add_argument("--"+name,required=True)
    ap.add_argument("--seeds",type=int,nargs="+",default=[17,42,2026])
    ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--lr",type=float,default=2e-4)
    ap.add_argument("--brand-aggregation",choices=["attention","mean"],default="attention")
    ap.add_argument("--dataset-audit",default=None,help="Optional audit JSON containing per-image SHA256 hashes")
    args=ap.parse_args()
    if len(set(args.seeds))!=len(args.seeds): raise SystemExit("Seeds must be unique.")
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    fixed_inputs={k:getattr(args,k.replace("-","_")) for k in
        ("train-annotations","val-annotations","train-triplets","val-triplets")}
    input_hashes={k:digest(v) for k,v in fixed_inputs.items()}
    if args.dataset_audit:
        input_hashes["dataset-audit"]=digest(args.dataset_audit)
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"seeds":args.seeds,
              "fixed_input_sha256":input_hashes,"fixed_image_root":str(Path(args.image_root).resolve()),
              "epochs":args.epochs,"batch_size":args.batch_size,"learning_rate":args.lr,
              "brand_aggregation":args.brand_aggregation,
              "split_policy":"All seeds reuse byte-identical annotations and triplet manifests; no per-seed resplitting."}
    (out/"experiment_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    results=[]
    for seed in args.seeds:
        run_dir=out/f"seed_{seed}"; run_dir.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,"scripts/train_semantic_layout_planner.py",
             "--train-annotations",args.train_annotations,"--val-annotations",args.val_annotations,
             "--train-triplets",args.train_triplets,"--val-triplets",args.val_triplets,
             "--image-root",args.image_root,"--output",str(run_dir),
             "--epochs",str(args.epochs),"--batch-size",str(args.batch_size),
             "--lr",str(args.lr),"--brand-aggregation",args.brand_aggregation,"--seed",str(seed)]
        proc=subprocess.run(cmd,check=False)
        item={"seed":seed,"output":str(run_dir),"returncode":proc.returncode}
        results.append(item)
        (out/"seed_runs.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        if proc.returncode:
            raise SystemExit(f"Seed {seed} failed with exit code {proc.returncode}; completed runs retained.")
    print(json.dumps({"experiment_manifest":str(out/"experiment_manifest.json"),"runs":results},indent=2))

if __name__=="__main__": main()
