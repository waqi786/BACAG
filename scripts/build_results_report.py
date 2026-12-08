#!/usr/bin/env python3
"""Build result tables, figures and RESULTS.md from real pipeline outputs.

Only values found in results/ are written. A missing run is reported as pending,
never filled with an estimate. Figures use blue and orange as primary colours,
green, red and purple as secondary colours, solid black outlines, and 900 dpi JPEG.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

PRIMARY = {"attention": "#1F5FBF", "mean": "#F28C28"}
SECONDARY = {"green": "#2E9E5B", "red": "#D62728", "purple": "#7B3FA0"}
DPI = 900
METHOD_LABELS = {"attention": "Attention aggregation (BACAG)", "mean": "Mean aggregation (ablation)"}
METRICS = [
    ("mean_iou_on_gt", "Mean IoU on ground truth", "higher"),
    ("f1", "Macro F1", "higher"),
    ("precision", "Macro precision", "higher"),
    ("recall", "Macro recall", "higher"),
    ("mean_center_error_on_gt", "Mean centre error (normalised)", "lower"),
]


def load_seed_metrics(results: Path, method: str) -> dict[int, dict]:
    found = {}
    for path in sorted((results / "planner" / method).glob("metrics_seed_*.json")):
        seed = int(path.stem.rsplit("_", 1)[1])
        found[seed] = json.loads(path.read_text(encoding="utf-8"))["macro_mean"]
    return found


def summarise(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    spread = statistics.stdev(values) if len(values) > 1 else None
    return {"n": len(values), "mean": statistics.fmean(values), "sd": spread,
            "min": min(values), "max": max(values)}


def fmt(summary: dict) -> str:
    if summary.get("n", 0) == 0:
        return "pending"
    if summary["sd"] is None:
        return f"{summary['mean']:.4f} (n=1)"
    return f"{summary['mean']:.4f} ± {summary['sd']:.4f} (n={summary['n']})"


def write_table(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()) if rows else ["status"])
        writer.writeheader()
        writer.writerows(rows or [{"status": "pending"}])


def make_figure(table: dict, out_dir: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    available = {m: v for m, v in table.items() if any(s.get("n", 0) for s in v.values())}
    if not available:
        return None
    metric_keys = [key for key, _, _ in METRICS if any(available[m][key].get("n", 0) for m in available)]
    fig, axis = plt.subplots(figsize=(9.0, 5.6))
    width = 0.36
    for index, method in enumerate(available):
        means, errors = [], []
        for key in metric_keys:
            s = available[method][key]
            means.append(s.get("mean", 0.0))
            errors.append(s.get("sd") or 0.0)
        positions = [i + (index - 0.5) * width for i in range(len(metric_keys))]
        axis.bar(positions, means, width, yerr=errors, capsize=6,
                 color=PRIMARY.get(method, SECONDARY["green"]), edgecolor="black", linewidth=1.6,
                 label=METHOD_LABELS.get(method, method), error_kw={"elinewidth": 1.4, "ecolor": "black"})
    axis.set_xticks(range(len(metric_keys)))
    axis.set_xticklabels([next(label for k, label, _ in METRICS if k == key) for key in metric_keys],
                         rotation=12, ha="right", fontsize=11)
    axis.set_ylabel("Value on held-out validation split (mean ± SD over seeds)", fontsize=11)
    values = [available[m][k]["mean"] for m in available for k in metric_keys if available[m][k].get("n")]
    top = max(values) if values else 1.0
    axis.set_ylim(0, top * 1.25 if top > 0 else 1.0)
    for spine in axis.spines.values():
        spine.set_linewidth(1.6)
        spine.set_color("black")
    axis.legend(frameon=True, edgecolor="black", fontsize=10)
    axis.set_title("Semantic layout planner: aggregation ablation", fontsize=13, pad=12)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "fig_planner_aggregation.jpg"
    fig.savefig(path, dpi=DPI, format="jpg", pil_kwargs={"quality": 95})
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    results = Path(args.results)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    table: dict[str, dict] = {}
    rows = []
    for method in ("attention", "mean"):
        seeds = load_seed_metrics(results, method)
        table[method] = {}
        for key, label, direction in METRICS:
            summary = summarise([seeds[s][key] for s in sorted(seeds) if seeds[s].get(key) is not None])
            table[method][key] = summary
            rows.append({"method": method, "metric": key, "direction": direction,
                         "n_seeds": summary.get("n", 0), "mean": summary.get("mean", ""),
                         "sd": summary.get("sd", "") or "", "min": summary.get("min", ""),
                         "max": summary.get("max", ""), "summary": fmt(summary)})
    write_table(rows, output / "planner_aggregation_summary.csv")
    figure = make_figure(table, output)

    lines = [
        "# BACAG results",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat()} from files in this folder.",
        "Every number below was computed by the pipeline. Pending means the run has not produced output.",
        "",
        "## Semantic layout planner (validation split)",
        "",
        "| Metric | " + " | ".join(METHOD_LABELS[m] for m in table) + " |",
        "|---|" + "---|" * len(table),
    ]
    for key, label, direction in METRICS:
        cells = [fmt(table[m][key]) for m in table]
        lines.append(f"| {label} ({direction} is better) | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Seeds: 17, 42, 2026 (planned). A planner comparison is only interpretable when every seed "
        "of both methods has finished.",
        "",
        "## Generation, OCR, retrieval and human evaluation",
        "",
        "Pending. These require renderer outputs, frozen OCR and retrieval predictions, and a human study.",
        "",
    ]
    if figure:
        lines += ["![Planner aggregation ablation](tables_and_figures/fig_planner_aggregation.jpg)", ""]
    (output.parent / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output / 'planner_aggregation_summary.csv'}" + (f" and {figure}" if figure else ""))


if __name__ == "__main__":
    main()
