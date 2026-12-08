#!/usr/bin/env python3
"""End-to-end BACAG pipeline runner.

Runs every stage in order, stops at the first failed gate, and skips stages whose
inputs have not changed since they last succeeded, so an interrupted run resumes
where it stopped. Stages that need a GPU or a human-verified dataset are gated:
when a gate fails the runner records the reason in results/STATUS.md and exits
with code 2 instead of producing numbers from incomplete inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for path in paths:
        if path.is_dir():
            for child in sorted(p for p in path.rglob("*") if p.is_file()):
                h.update(str(child.relative_to(path)).encode())
                h.update(str(child.stat().st_size).encode())
                h.update(sha256_of(child).encode())
        elif path.is_file():
            h.update(str(path).encode())
            h.update(sha256_of(path).encode())
        else:
            h.update(f"missing:{path}".encode())
    return h.hexdigest()


def gpu_present() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = ["curated_manifest", "image_root", "annotations", "workspace", "results_dir", "seeds"]
    missing = [key for key in required if key not in config]
    if missing:
        raise SystemExit(f"pipeline config missing keys: {missing}")
    return config


def filter_annotations(annotation_path: Path, image_paths: set[str], output: Path) -> int:
    kept = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with annotation_path.open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("image_path") in image_paths:
                target.write(json.dumps(record) + "\n")
                kept += 1
    return kept


def split_image_paths(split_csv: Path, split_name: str) -> set[str]:
    import csv

    with split_csv.open(newline="", encoding="utf-8") as stream:
        return {row["image_path"] for row in csv.DictReader(stream) if row.get("split") == split_name}


@dataclass
class StageResult:
    name: str
    status: str
    detail: str = ""
    seconds: float = 0.0
    outputs: list[str] = field(default_factory=list)


class Gate(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Pipeline:
    def __init__(self, config: dict, root: Path, force: bool):
        self.config = config
        self.root = root
        self.force = force
        self.results = root / config["results_dir"]
        self.state_dir = self.results / "stage_state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = root / config["workspace"]
        self.outcomes: list[StageResult] = []

    def p(self, relative: str) -> Path:
        return self.root / relative

    def run_cmd(self, args: list[str]) -> None:
        proc = subprocess.run([PY, *args], cwd=self.root, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(args)}")

    def stage(self, name: str, inputs: list[Path], outputs: list[Path], action, optional: bool = False) -> None:
        state_file = self.state_dir / f"{name}.json"
        digest = fingerprint(inputs)
        if state_file.is_file() and not self.force:
            previous = json.loads(state_file.read_text(encoding="utf-8"))
            if previous.get("status") == "ok" and previous.get("input_fingerprint") == digest \
                    and all(Path(o).exists() for o in previous.get("outputs", [])):
                self.outcomes.append(StageResult(name, "skipped (up to date)"))
                print(f"[skip] {name}: inputs unchanged")
                return
        print(f"[run ] {name}")
        started = time.time()
        try:
            detail = action() or ""
            status = "ok"
        except Gate as gate:
            detail = gate.reason
            status = "blocked"
        except RuntimeError as error:
            detail = str(error)
            status = "failed"
        elapsed = time.time() - started
        record = {
            "stage": name,
            "status": status,
            "detail": detail,
            "seconds": round(elapsed, 2),
            "input_fingerprint": digest,
            "outputs": [str(o) for o in outputs],
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        state_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
        self.outcomes.append(StageResult(name, status, detail, elapsed, [str(o) for o in outputs]))
        print(f"[{status:7}] {name} {('- ' + detail) if detail else ''}")
        if status != "ok" and not optional:
            raise StopPipeline()

    def write_status(self) -> None:
        lines = [
            "# BACAG pipeline status",
            "",
            f"Generated: {datetime.now(timezone.utc).isoformat()}",
            "",
            "| Stage | Status | Detail |",
            "|---|---|---|",
        ]
        for outcome in self.outcomes:
            detail = outcome.detail.replace("|", "/").replace("\n", " ")
            lines.append(f"| {outcome.name} | {outcome.status} | {detail} |")
        lines += [
            "",
            "Numbers appear in the paper only when the stage that produces them reports status ok.",
            "A blocked or failed stage means the claims that depend on it are not evaluable yet.",
        ]
        (self.results / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.results / "STATUS.json").write_text(
            json.dumps([o.__dict__ for o in self.outcomes], indent=2), encoding="utf-8")

    def require_file(self, path: Path, what: str) -> None:
        if not path.is_file():
            raise Gate(f"{what} not found at {path.relative_to(self.root)}")

    def stage_data_gate(self) -> str:
        manifest = self.p(self.config["curated_manifest"])
        self.require_file(manifest, "curated manifest (brand_id, product_id, split_group, license_status)")
        self.require_file(self.p(self.config["annotations"]), "verified semantic annotations")
        completed = subprocess.run(
            [PY, "scripts/preflight.py", "--manifest", str(manifest),
             "--image-root", str(self.p(self.config["image_root"])), "--require-annotations"],
            cwd=self.root, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            try:
                issues = json.loads(completed.stdout)["issues"]
            except (json.JSONDecodeError, KeyError):
                issues = [completed.stdout.strip() or completed.stderr.strip()]
            raise Gate("preflight failed: " + "; ".join(issues[:5]) + (" ..." if len(issues) > 5 else ""))
        return "preflight passed"

    def stage_annotation_validation(self) -> str:
        report = self.results / "annotation_validation.json"
        self.run_cmd(["scripts/validate_annotations.py", "--annotations", str(self.p(self.config["annotations"])),
                      "--dataset-root", str(self.p(self.config["image_root"])), "--report", str(report)])
        return str(report.relative_to(self.root))

    def stage_splits(self) -> str:
        split_dir = self.workspace / "splits"
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.p(self.config["curated_manifest"])
        seed = str(self.config["split_seed"])
        self.run_cmd(["scripts/build_reference_conditioned_splits.py", "--input", str(manifest),
                      "--output", str(split_dir / "seen_brand.csv"), "--protocol", "seen_brand",
                      "--brand-shots", "3", "--min-train-products", "3", "--min-query-products", "3",
                      "--seed", seed])
        heldout = self.config.get("heldout_brands", [])
        if heldout:
            self.run_cmd(["scripts/build_reference_conditioned_splits.py", "--input", str(manifest),
                          "--output", str(split_dir / "unseen_brand.csv"), "--protocol", "unseen_brand",
                          "--heldout-brands", ",".join(heldout), "--brand-shots", "3",
                          "--min-train-products", "3", "--min-query-products", "3", "--seed", seed])
        return "splits written"

    def stage_triplets(self) -> str:
        split_csv = self.workspace / "splits" / "seen_brand.csv"
        ref_dir = self.workspace / "references"
        ref_dir.mkdir(parents=True, exist_ok=True)
        crop_dir = self.workspace / "crops"
        for split in ("train", "validation", "test"):
            base = ref_dir / f"{split}_3shot.csv"
            enriched = ref_dir / f"{split}_3shot_with_crops.csv"
            self.run_cmd(["scripts/build_reference_triplets.py", "--manifest", str(split_csv),
                          "--image-root", str(self.p(self.config["image_root"])), "--target-split", split,
                          "--brand-shots", "3", "--seed", str(self.config["split_seed"]), "--output", str(base)])
            self.run_cmd(["scripts/build_product_reference_crops.py", "--triplets", str(base),
                          "--annotations", str(self.p(self.config["annotations"])),
                          "--image-root", str(self.p(self.config["image_root"])),
                          "--output-dir", str(crop_dir), "--output-csv", str(enriched)])
        return "reference manifests with product crops written"

    def stage_planner_inputs(self) -> str:
        split_csv = self.workspace / "splits" / "seen_brand.csv"
        annotations = self.p(self.config["annotations"])
        out = self.workspace / "planner_inputs"
        counts = {}
        for split_name, file_name in (("train", "train_annotations.jsonl"), ("validation", "val_annotations.jsonl")):
            paths = split_image_paths(split_csv, split_name)
            if not paths:
                raise Gate(f"split '{split_name}' is empty in {split_csv.relative_to(self.root)}")
            counts[split_name] = filter_annotations(annotations, paths, out / file_name)
        empty = [name for name, count in counts.items() if count == 0]
        if empty:
            raise Gate(f"no verified annotations for split(s): {', '.join(empty)}")
        return f"planner annotations per split: {counts}"

    def planner_train(self, aggregation: str) -> str:
        inputs = self.workspace / "planner_inputs"
        ref_dir = self.workspace / "references"
        out = self.workspace / "planner_runs" / aggregation
        out.mkdir(parents=True, exist_ok=True)
        self.run_cmd(["scripts/run_planner_seeds.py",
                      "--train-annotations", str(inputs / "train_annotations.jsonl"),
                      "--val-annotations", str(inputs / "val_annotations.jsonl"),
                      "--train-triplets", str(ref_dir / "train_3shot_with_crops.csv"),
                      "--val-triplets", str(ref_dir / "validation_3shot_with_crops.csv"),
                      "--image-root", str(self.p(self.config["image_root"])),
                      "--output", str(out),
                      "--seeds", *[str(s) for s in self.config["seeds"]],
                      "--epochs", str(self.config["planner_epochs"]),
                      "--batch-size", str(self.config["planner_batch_size"]),
                      "--lr", str(self.config["planner_lr"]),
                      "--brand-aggregation", aggregation])
        return f"planner trained ({aggregation})"

    def planner_evaluate(self, aggregation: str) -> str:
        ref_dir = self.workspace / "references"
        inputs = self.workspace / "planner_inputs"
        runs = self.workspace / "planner_runs" / aggregation
        eval_dir = self.results / "planner" / aggregation
        eval_dir.mkdir(parents=True, exist_ok=True)
        for seed in self.config["seeds"]:
            run_dir = runs / f"seed_{seed}"
            checkpoint = run_dir / "best_semantic_layout_planner.pt"
            self.require_file(checkpoint, f"planner checkpoint for seed {seed}")
            predictions = eval_dir / f"predictions_seed_{seed}.jsonl"
            self.run_cmd(["scripts/predict_semantic_layout.py",
                          "--annotations", str(inputs / "val_annotations.jsonl"),
                          "--triplets", str(ref_dir / "validation_3shot_with_crops.csv"),
                          "--image-root", str(self.p(self.config["image_root"])),
                          "--checkpoint", str(checkpoint), "--output", str(predictions),
                          "--expected-target-split", "validation"])
            self.run_cmd(["scripts/evaluate_boxes.py", "--predictions", str(predictions),
                          "--output", str(eval_dir / f"metrics_seed_{seed}.json"),
                          "--bootstrap", str(self.config["bootstrap_replicates"]),
                          "--seed", str(seed),
                          "--per-query-output", str(eval_dir / f"per_query_seed_{seed}.jsonl"),
                          "--method", f"planner_{aggregation}"])
        return f"planner evaluated ({aggregation}, validation split)"

    def stage_renderer(self) -> str:
        if not gpu_present():
            raise Gate("renderer training and generation need a CUDA GPU; none was detected on this machine")
        ref_dir = self.workspace / "references"
        out = self.workspace / "renderer_runs"
        self.run_cmd(["scripts/run_renderer_seeds.py",
                      "--notebook", str(self.p(self.config["renderer_notebook"])),
                      "--triplets", str(ref_dir / "train_3shot_with_crops.csv"),
                      "--eval-triplets", str(ref_dir / "test_3shot_with_crops.csv"),
                      "--planner-checkpoint", str(self.workspace / "planner_runs" / "attention" / "seed_17" / "best_semantic_layout_planner.pt"),
                      "--output", str(out),
                      "--seeds", *[str(s) for s in self.config["seeds"]],
                      "--timeout", str(self.config["renderer_timeout_seconds"])])
        raise Gate("renderer finished, but generated outputs are not yet exported to the prediction "
                   "format used by evaluate_creatives.py; see docs/RUN_ON_GPU.md")

    def stage_report(self) -> str:
        self.run_cmd(["scripts/build_results_report.py", "--results", str(self.results),
                      "--output", str(self.results / "tables_and_figures")])
        return "tables and figures written"

    def run(self) -> int:
        cfg = self.config
        manifest = self.p(cfg["curated_manifest"])
        annotations = self.p(cfg["annotations"])
        try:
            self.stage("data_gate", [manifest, annotations], [], self.stage_data_gate)
            self.stage("annotation_validation", [annotations], [self.results / "annotation_validation.json"],
                       self.stage_annotation_validation)
            split_csv = self.workspace / "splits" / "seen_brand.csv"
            self.stage("splits", [manifest], [split_csv], self.stage_splits)
            self.stage("triplets", [split_csv], [], self.stage_triplets)
            self.stage("planner_inputs", [split_csv, annotations], [], self.stage_planner_inputs)
            for aggregation in ("attention", "mean"):
                self.stage(f"planner_train_{aggregation}", [self.workspace / "planner_inputs"],
                           [self.workspace / "planner_runs" / aggregation],
                           lambda a=aggregation: self.planner_train(a))
                self.stage(f"planner_eval_{aggregation}", [self.workspace / "planner_runs" / aggregation],
                           [self.results / "planner" / aggregation], lambda a=aggregation: self.planner_evaluate(a))
            self.stage("renderer", [self.workspace / "references"], [self.workspace / "renderer_runs"],
                       self.stage_renderer, optional=True)
            self.stage("report", [self.results], [self.results / "tables_and_figures"], self.stage_report,
                       optional=True)
        except StopPipeline:
            pass
        finally:
            self.write_status()
        blocked = [o for o in self.outcomes if o.status in {"blocked", "failed"}]
        print(f"Status written to {self.results / 'STATUS.md'}")
        return 2 if blocked else 0


class StopPipeline(Exception):
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(REPO / "configs" / "pipeline.json"))
    parser.add_argument("--force", action="store_true", help="Ignore saved stage state and rerun every stage.")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    code = Pipeline(config, REPO, args.force).run()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
