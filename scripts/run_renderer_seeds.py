#!/usr/bin/env python3
"""Execute the renderer notebook once per seed with shared fixed inputs and isolated outputs."""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--notebook",default="BACAG_End_to_End.ipynb")
    ap.add_argument("--triplets",required=True,help="Fixed training k-shot reference-set CSV")
    ap.add_argument("--eval-triplets",required=True,help="Separate validation/test/held-out-brand reference-set CSV")
    ap.add_argument("--planner-checkpoint",required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--seeds",type=int,nargs="+",default=[17,42,2026])
    ap.add_argument("--timeout",type=int,default=-1)
    ap.add_argument("--dataset-audit",default=None,help="Optional per-image SHA256 dataset audit JSON")
    args=ap.parse_args()
    notebook=Path(args.notebook).resolve(); triplets=Path(args.triplets).resolve()
    eval_triplets=Path(args.eval_triplets).resolve()
    planner=Path(args.planner_checkpoint).resolve(); out=Path(args.output).resolve()
    for p in (notebook,triplets,eval_triplets,planner):
        if not p.is_file(): raise SystemExit(f"Required fixed input missing: {p}")
    if len(set(args.seeds))!=len(args.seeds): raise SystemExit("Seeds must be unique.")
    out.mkdir(parents=True,exist_ok=True)
    hashes={"notebook":sha256(notebook),"training_reference_manifest":sha256(triplets),
            "evaluation_reference_manifest":sha256(eval_triplets),
            "planner_checkpoint":sha256(planner)}
    if args.dataset_audit:
        audit=Path(args.dataset_audit).resolve()
        if not audit.is_file(): raise SystemExit(f"Dataset audit file missing: {audit}")
        hashes["dataset_audit"]=sha256(audit)
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"seeds":args.seeds,
        "sha256":hashes,
        "policy":"Same notebook, reference manifest and planner checkpoint for every seed; isolated checkpoint/output directory per seed."}
    (out/"renderer_experiment_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    runs=[]
    for seed in args.seeds:
        seed_dir=out/f"seed_{seed}"; seed_dir.mkdir(parents=True,exist_ok=True)
        output_name=f"BACAG_seed_{seed}.ipynb"
        env=os.environ.copy()
        env["BACAG_EXPERIMENT_SEED"]=str(seed)
        env["BACAG_EXPERIMENT_DIR"]=str(seed_dir/"artifacts")
        env["BACAG_REFERENCE_TRIPLETS_CSV"]=str(triplets)
        env["BACAG_EVAL_REFERENCE_TRIPLETS_CSV"]=str(eval_triplets)
        env["BACAG_SEMANTIC_LAYOUT_CHECKPOINT"]=str(planner)
        env["BACAG_RUN_RENDERER_SMOKE_TEST"]="1"
        cmd=[sys.executable,"-m","jupyter","nbconvert","--to","notebook","--execute",
             str(notebook),"--output",output_name,"--output-dir",str(seed_dir),
             f"--ExecutePreprocessor.timeout={args.timeout}"]
        proc=subprocess.run(cmd,env=env,check=False)
        item={"seed":seed,"returncode":proc.returncode,
              "executed_notebook":str(seed_dir/output_name),"artifact_dir":str(seed_dir/"artifacts")}
        runs.append(item)
        (out/"renderer_seed_runs.json").write_text(json.dumps(runs,indent=2),encoding="utf-8")
        if proc.returncode:
            raise SystemExit(f"Renderer seed {seed} failed with exit code {proc.returncode}; earlier outputs retained.")
    print(json.dumps({"manifest":str(out/"renderer_experiment_manifest.json"),"runs":runs},indent=2))

if __name__=="__main__": main()
