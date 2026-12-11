import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "BACAG_full_pipeline.ipynb"

MD = []
CODE = []


def md(text):
    MD.append(text)


def code(text):
    CODE.append(text)


md("""# BACAG: poori pipeline (ek notebook, ek run)

Ye notebook BACAG ka poora pipeline chalata hai: license check, synthetic aur CC0 ads ka data, leakage-safe splits, OCR, renderer ki training (joint aur sequential, teen seeds), generated ads ka evaluation, statistics, figures aur report.

**Important:** kuch cheezein abhi notebook mein implement nahi hain, aur wo "NOT RUN" likhi jayengi, fake numbers nahi:
- Inference par layout aur brand conditioning (generation script) abhi nahi likha gaya.
- Baselines (CreatiDesign, PosterMaker, MS-Diffusion, DSD) ka code abhi integrate nahi hua.
- PKU PosterLayout real data ke liye Release Agreement chahiye.
- Brand10 ki images is notebook mein shamil nahi hain.

Smoke mode: `BACAG_SMOKE=1` set karke CPU par chhota run hota hai, jo pipeline ke sab CPU parts test karta hai.
""")

code('''import os, sys, json, subprocess, time, hashlib
from pathlib import Path

SMOKE = os.environ.get("BACAG_SMOKE", "0") == "1"
REPO = Path(os.environ.get("BACAG_REPO", "/kaggle/working/BACAG"))
WORK = Path(os.environ.get("BACAG_WORK", "/kaggle/working/bacag_run"))
N_BRANDS = 2 if SMOKE else 100
ADS_PER_PRODUCT = 2 if SMOKE else 8
OCR_STEPS = 20 if SMOKE else 6000
RENDER_STEPS = 5 if SMOKE else 300
SEEDS = [17, 42, 2026]
MODES = ["joint", "sequential"]
GPU_OK = False
RUN_BASELINES = False
WORK.mkdir(parents=True, exist_ok=True)
(WORK / "logs").mkdir(exist_ok=True)
print("smoke:", SMOKE, "| repo:", REPO, "| work:", WORK)
''')

code('''# Repo mojood nahi to clone karo (Kaggle par internet chahiye).
if not REPO.exists():
    subprocess.run(["git", "clone", "-q", "https://github.com/waqi786/BACAG.git", str(REPO)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO), "pull", "-q", "--ff-only"], check=False)
print("repo ready:", (REPO / "scripts").exists())
''')

code('''# GPU check. GPU na ho to renderer aur OCR training skip hongi.
try:
    import torch
    GPU_OK = torch.cuda.is_available() and not SMOKE
    print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "| GPU cells chalengi:", GPU_OK)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), "| memory GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
except ImportError:
    print("torch nahi mila, GPU cells skip")
''')

code('''# Unit tests: pura test suite chalao. Koi test fail ho to notebook yahin ruk jaye.
r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(REPO / "tests")], capture_output=True, text=True, cwd=REPO)
print(r.stdout[-1200:])
(WORK / "logs" / "pytest.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
assert r.returncode == 0, "tests fail hue, pehle unhe theek karo"
''')

code('''# CC0 product photos (StockImages-CC0, dataset card: cc0-1.0). Smoke mode mein ye skip hota hai.
P_DIR = WORK / "cc0_products"
P_DIR.mkdir(exist_ok=True)
cc0_ok = False
if not SMOKE:
    try:
        from datasets import load_dataset
        from PIL import Image
        from datetime import date
        sys.path.insert(0, str(REPO / "scripts"))
        import license_verify as lv
        ds = load_dataset("KoalaAI/StockImages-CC0", split="train")
        recs, failed = [], []
        for i in range(len(ds)):
            try:
                ex = ds[i]
                img = next((v for v in ex.values() if isinstance(v, Image.Image)), None)
                if img is None:
                    raise ValueError("no image field")
                if min(img.size) < 200:
                    failed.append({"index": i, "reason": f"too small {img.size}"})
                    continue
                path = P_DIR / f"{i:05d}.png"
                img.convert("RGB").save(path)
                recs.append({"image_id": f"koala-{i:05d}", "source_url": "https://huggingface.co/datasets/KoalaAI/StockImages-CC0",
                             "creator": "not provided per image; dataset card says compiled from CC0 sources",
                             "license_id": "CC0-1.0", "license_name": "CC0 1.0", "license_url": lv.ALLOWED["CC0-1.0"]["url"],
                             "download_date": str(date.today()), "sha256": lv.sha256_file(path)})
            except Exception as e:
                failed.append({"index": i, "reason": type(e).__name__ + ": " + str(e)[:200]})
        ok = [r for r in recs if lv.verify(r)[0]]
        (P_DIR / "license_records.jsonl").write_text("\\n".join(json.dumps(r) for r in ok) + "\\n", encoding="utf-8")
        (P_DIR / "failed_records.jsonl").write_text("\\n".join(json.dumps(r) for r in failed) + "\\n", encoding="utf-8")
        cc0_ok = len(ok) > 0
        print("CC0 photos kept:", len(ok), "| failed:", len(failed), "| rows:", len(ds))
    except Exception as e:
        print("CC0 download nahi hua:", type(e).__name__, str(e)[:200])
else:
    print("smoke: CC0 download skip")
''')

code('''# Synthetic ads: fictional brands, exact boxes aur text labels. CC0 photos ho to unhe product ki jagah use karo.
ADS = WORK / "ads"
gen_args = [sys.executable, str(REPO / "scripts" / "generate_synthetic_brands.py"), "--output", str(ADS),
            "--brands", str(N_BRANDS), "--products-per-brand", "2", "--ads-per-product", str(ADS_PER_PRODUCT),
            "--seed", "17", "--clear-overlap"]
if cc0_ok:
    gen_args += ["--product-dir", str(P_DIR)]
if not (ADS / "annotations.jsonl").exists():
    subprocess.run(gen_args, check=True, cwd=REPO)
print("ads annotations:", sum(1 for _ in open(ADS / "annotations.jsonl")))
''')

code('''# Leakage-safe splits aur layout check. Violation zero honi chahiye.
subprocess.run([sys.executable, str(REPO / "scripts" / "dataset_split.py"), str(ADS / "annotations.jsonl"),
                "--output", str(ADS / "annotations_split.jsonl")], check=True, cwd=REPO)
sys.path.insert(0, str(REPO / "scripts"))
import ad_metrics as am
rows = [json.loads(l) for l in open(ADS / "annotations_split.jsonl")]
viol = [v for r in rows for v in am.layout_violations(r["boxes_px"], 1024)]
from collections import Counter
print("splits:", dict(Counter(r["split"] for r in rows)))
print("layout violations:", len(viol))
assert not viol, "layout violations mili, generator theek karo"
''')

code('''# OCR CRNN training (GPU par). Result synthetic text par hai, real brand typography par nahi.
OCR_CKPT = REPO / "bacag_workspace" / "checkpoints" / "ocr_crnn.pt"
OCR_METRICS = WORK / "ocr_metrics.json"
if GPU_OK and not OCR_CKPT.exists():
    OCR_CKPT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(REPO / "scripts" / "train_ocr_crnn.py"), "--annotations", str(ADS / "annotations.jsonl"),
                    "--image-root", str(ADS), "--steps", str(OCR_STEPS), "--output", str(OCR_CKPT),
                    "--metrics", str(OCR_METRICS)], check=True, cwd=REPO)
print("OCR checkpoint:", OCR_CKPT.exists(), "| GPU cells:", GPU_OK)
''')

code('''# Renderer runs: joint aur sequential, har seed ke liye. Agar result pehle se hai to skip (resume).
RENDER_OUT = WORK / "renderer"
render_status = {}
for mode in MODES:
    for seed in SEEDS:
        tag = f"{mode}_seed{seed}"
        summary = RENDER_OUT / f"{mode}_seed{seed}" / "summary.json"
        if summary.exists():
            render_status[tag] = "resumed"
            continue
        if not GPU_OK:
            render_status[tag] = "NOT RUN (GPU nahi)"
            continue
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_sdxl_renderer.py"), "--annotations", str(ADS / "annotations_split.jsonl"),
                            "--image-root", str(ADS), "--ocr-checkpoint", str(OCR_CKPT), "--mode", mode, "--seed", str(seed),
                            "--steps", str(RENDER_STEPS), "--lr", "1e-4", "--checkpoint-every", "150",
                            "--output-dir", str(RENDER_OUT)], capture_output=True, text=True, cwd=REPO)
        (WORK / "logs" / f"{tag}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
        render_status[tag] = "ok" if r.returncode == 0 else f"failed rc={r.returncode}"
print(json.dumps(render_status, indent=2))
''')

code('''# Generated ads ka evaluation. Generation script abhi nahi likha gaya, is liye ye blocked hai.
GEN_DIR = WORK / "generated"
eval_status = {}
if not GEN_DIR.exists() or not any(GEN_DIR.glob("*.png")):
    eval_status["generated_ads"] = "NOT RUN: generation script (inference conditioning) abhi implement nahi hai"
else:
    subprocess.run([sys.executable, str(REPO / "scripts" / "eval_generated.py"), "--annotations", str(ADS / "annotations_split.jsonl"),
                    "--generated-dir", str(GEN_DIR), "--ocr-checkpoint", str(OCR_CKPT), "--output", str(WORK / "eval_generated.json")],
                   check=True, cwd=REPO)
    eval_status["generated_ads"] = "ok"
print(eval_status)
''')

code('''# Baselines: abhi koi bhi baseline integrate nahi hua, is liye sab "NOT RUN" hain.
BASELINES = {name: "NOT RUN: code integrate nahi hua" for name in ["CreatiDesign", "PosterMaker", "MS-Diffusion", "DSD"]}
print(json.dumps(BASELINES, indent=2))
''')

code('''# Statistics: har mode ke liye last-100 totals ko seed-wise paired Wilcoxon se compare karo.
# Teen seeds par test kamzor hai, is liye p-value ke saath n bhi report hota hai.
import glob
from scipy import stats
logs = {}
for f in glob.glob(str(RENDER_OUT / "*" / "summary.json")):
    s = json.loads(Path(f).read_text(encoding="utf-8"))
    logs.setdefault(s["mode"], {})[s["seed"]] = s["last_100_mean"]["total"]
stat_report = {"n_pairs": 0, "p_value": None, "note": "renderer runs abhi nahi hue"}
if set(logs) == set(MODES):
    common = sorted(set(logs["joint"]) & set(logs["sequential"]))
    if len(common) >= 2:
        a = [logs["joint"][s] for s in common]
        b = [logs["sequential"][s] for s in common]
        stat_report = {"n_pairs": len(common), "p_value": float(stats.wilcoxon(a, b).pvalue),
                       "note": "training totals, plumbing; paper result nahi"}
(WORK / "stats.json").write_text(json.dumps(stat_report, indent=2), encoding="utf-8")
print(stat_report)
''')

code('''# Figures: 900 dpi, bold black outline, blue/orange/red/green primary, purple/brown secondary, axes data se thoda bahar.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = WORK / "figures"
FIG.mkdir(exist_ok=True)
PAL = {"blue": "#1f77b4", "orange": "#ff7f0e", "red": "#d62728", "green": "#2ca02c", "purple": "#7b3fa0", "brown": "#8c564b"}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "black", "axes.linewidth": 1.6, "xtick.major.width": 1.4, "ytick.major.width": 1.4})
vals = {m: [logs[m][s] for s in sorted(logs[m])] for m in logs} if logs else {}
fig, ax = plt.subplots(figsize=(7, 4.5))
if vals:
    for i, (m, v) in enumerate(vals.items()):
        ax.bar(i, sum(v) / len(v), color=PAL["blue"] if m == "joint" else PAL["orange"], edgecolor="black", linewidth=1.6, label=m)
    ax.set_xticks(range(len(vals)), list(vals))
    ax.set_ylabel("mean training total loss")
    ax.legend(frameon=True, edgecolor="black")
    ymax = max(sum(v) / len(v) for v in vals.values())
    ax.set_ylim(0, ymax * 1.25)
else:
    ax.text(0.5, 0.5, "renderer results abhi nahi (NOT RUN)", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "renderer_training_totals.png", dpi=900)
plt.close(fig)
print("saved:", list((FIG).glob("*.png")))
''')

code('''# Report: sab numbers JSON files se aate hain, notebook mein koi number hardcode nahi.
report = ["# BACAG run report", "", f"Smoke: {SMOKE}", "", "## Renderer runs"]
report += [f"- {k}: {v}" for k, v in render_status.items()]
report += ["", "## Generated ads evaluation"] + [f"- {k}: {v}" for k, v in eval_status.items()]
report += ["", "## Baselines"] + [f"- {k}: {v}" for k, v in BASELINES.items()]
report += ["", "## Statistics", "```", json.dumps(stat_report, indent=2), "```"]
(WORK / "REPORT.md").write_text("\\n".join(report) + "\\n", encoding="utf-8")
print("\\n".join(report))
''')

code('''# Package: requirements aur hash manifest, phir zip.
import zipfile
req = WORK / "requirements.txt"
req.write_text("diffusers\\ntransformers\\npeft\\naccelerate\\nsafetensors\\ndatasets\\npillow\\nnumpy\\nscipy\\nmatplotlib\\npytest\\n", encoding="utf-8")
manifest = {}
for p in sorted(WORK.rglob("*")):
    if p.is_file() and p.suffix not in (".zip",):
        manifest[str(p.relative_to(WORK))] = hashlib.sha256(p.read_bytes()).hexdigest()
(WORK / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
zpath = WORK.parent / "bacag_run_package.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in WORK.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(WORK))
print("package:", zpath, "| files:", len(manifest))
''')


def build():
    nb = nbf.v4.new_notebook()
    cells = []
    cells.append(nbf.v4.new_markdown_cell(MD[0]))
    for c in CODE:
        cells.append(nbf.v4.new_code_cell(c))
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    print(build())
