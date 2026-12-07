<img src="assests/bacag_banner.png">

<br>

# BACAG: Brand-Aware Controllable Advertising Generation

This repository contains the end-to-end BACAG pipeline for brand-aware advertisement generation and layout control. It combines dataset acquisition, brand-aware feature encoding, layout planning, and image rendering into one workflow designed for advertising creatives and marketing visuals.

The project is built around the notebook `BACAG_End_to_End.ipynb` and implements the full pipeline:

- data collection from MadVerse, VintageRed, PinkVector, OPA, CGL, and CreatiDesign sources
- brand and product feature encoding using CLIP-based embeddings
- layout layout planning with a transformer-based 4-element target predictor
- identity-preserving rendering using SDXL + ControlNet + IP-Adapter + LoRA
- ablation studies and evaluation for layout IoU and brand consistency

## Methodology Diagram
<img src="Methodlogy Diagram/methedology dig..png" alt="diagram" width="100%" />

## Project Overview

BACAG stands for Brand-Aware Controllable Advertising Generation. The system is designed to model the structure and identity of real advertisements and then generate new brand-consistent ads with controlled composition.

It includes the following major stages:

1. Dataset acquisition and preprocessing
2. Brand registry construction and annotation generation
3. Layout target extraction and normalization
4. Brand/product/text conditioning encoder training
5. Layout planner pretraining and fine-tuning
6. Renderer training with identity-aware conditioning
7. Evaluation, ablation testing, and visualization

## Repository Structure

```text
.
├── BACAG_End_to_End.ipynb         # main end-to-end training and generation pipeline
├── README.md                      # project overview and usage guide
├── requirements.txt               # Python dependencies
├── .gitignore                     # ignores large generated outputs and virtual environments
├── LICENSE                        # MIT license
├── CONTRIBUTING.md                 # contribution guidelines
├── bacag_workspace/
│   ├── data/
│   │   ├── annotations/
│   │   └── raw/
│   ├── checkpoints/
│   ├── layout_pretrain_checkpoints/
│   ├── renderer_checkpoints/
│   ├── generated/
│   ├── figures/
│   ├── tables/
│   └── logs/
├── pinkvector.zip
├── vintagered.zip
└── Proposal/
└── assests
```

## Key Features

- End-to-end ad-generation pipeline from raw inspiration data to generated visuals
- Brand-aware identity control using CLIP embeddings and brand reference groups
- Layout-aware generation for product, headline, logo, and CTA placement
- Diffusion-based rendering with control conditioning from depth maps
- A/B ablation analysis across brand and layout configurations
- Evaluation metrics for layout detection, brand consistency, and OCR-based quality

## Environment Setup

### Python version

It is recommended to use Python 3.10 or 3.11.

### Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# or
.venv\Scripts\activate      # Windows PowerShell

pip install -r requirements.txt
```

## Quick Start

1. Open the notebook `BACAG_End_to_End.ipynb` in Jupyter or VS Code.
2. Run the notebook cells in order to:
   - create the project folders
   - download or load the data sources
   - build the brand dataset
   - train the layout planner
   - train the renderer
   - generate sample advertisements
   - save metrics and visualizations
3. Check outputs in:
   - `bacag_workspace/generated/`
   - `bacag_workspace/figures/`
   - `bacag_workspace/tables/`
   - `bacag_workspace/logs/`

## Data Notes

This project expects the following data assets to be available in the repository workspace:

- `pinkvector.zip`
- `vintagered.zip`
- `bacag_workspace/data/raw/`
- optional downloaded MadVerse, OPA, CGL, and CreatiDesign data sources

Large raw datasets and checkpoints are not usually stored in GitHub repositories. They are better kept local or uploaded to a separate release/archive system.

## Training Flow

The notebook trains the system in stages:

- layout planning on external layout samples
- brand/product encoder training with contrastive matching
- joint fine-tuning for brand-aware layout control
- renderer training with depth-guided conditional diffusion
- generated-image evaluation and report export

## Outputs

After running the pipeline, the repo produces:

- generated ad samples
- evaluation CSVs
- ablation tables
- training curves
- summary reports and JSON metrics

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting changes.

## Disclaimer

This is a research-oriented project for creative advertising generation and experimental model training. Dataset access, GPU resources, and model download requirements may vary based on environment and network restrictions.
=======
# BACAG
Brand-aware ad generation pipeline for creative and marketing visuals. Builds datasets, trains layout models, and generates controllable brand-focused advertisements from real ad examples.

<div align="center">
  <img src="assests/thank_you_banner.png">
</div>

## Research status and claim boundaries

This repository is an active research prototype, not a validated production or state-of-the-art system. The current assets include design collections and a small annotation pilot; folder names do not establish commercial brand identity. Existing generic layout boxes and OCR regions are not verified product/logo/headline/CTA ground truth. Do not report semantic-layout accuracy, product-disjoint generalization, or unseen-brand few-shot performance until curated metadata, verified annotations, splits, and experiments exist.

The notebook has received static implementation fixes, but it has not been freshly trained end-to-end after those changes. Historical notebook outputs are exploratory and must not be treated as confirmatory results.

## Reproducible research workflow

See docs/PIPELINE_RUNBOOK.md, docs/DATASET_AUDIT.md, docs/EXPERIMENT_PROTOCOL.md, and paper/RESULTS_STATUS.md.

Start by creating an image inventory. This does not infer brands or licenses:

    python scripts/audit_dataset.py --root "Original Paper Datasets" --output bacag_workspace/data/audit/image_manifest.csv --source-dataset repository_assets --license-status unknown

Curate brand/product/provenance metadata from source records, independently annotate semantic regions, then run annotation validation and fail-closed preflight before training. GPU training, published-baseline parity, and human evaluation require separate executed experiments; no result is claimed by the presence of scripts alone.
