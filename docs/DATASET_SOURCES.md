# BACAG dataset source registry

Reviewed: 2026-12-08. Public availability is not permission to redistribute source images.

| Source | Scale reported | BACAG role | Rights caveat | Decision |
|---|---:|---|---|---|
| [MAdVerse](https://madverse24.github.io/) | 50,000+ ads; 11 categories, 51 subcategories, 524 brands | Primary real-ad taxonomy and candidate brand-disjoint evaluation | Annotation CC BY-NC 4.0; consortium does not own underlying ad-image copyright. Original source-site terms apply. | Priority 1; provenance and rights audit required |
| [CGL](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset) | 61,548 samples reported | Generic layout pretraining, not brand evaluation | Dataset card declares CC BY-NC-SA 4.0; verify upstream image terms. | Priority 2 |
| [CGL v2](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset-v2) | 60,548 train + 1,035 test in default config | Richer text/layout pretraining | Loader metadata reports license unknown; primarily Chinese. | Blocked pending license review |
| [CreatiDesign](https://huggingface.co/datasets/HuiZhang0812/CreatiDesign_dataset) | 393,738 samples; about 776 GB reported | Optional multi-condition design pretraining | Large download; verify dataset and model terms. | Optional; do not download full corpus by default |
| VintageRed / PinkVector | Unknown | Project-specific brand ads | The repository tracks 43 PinkVector and 51 VintageRed PNG files (94 files total; 93 unique contents after one exact duplicate). These are candidate source assets, not yet verified brand/product annotations; provenance and rights must be audited. | Blocked pending authorized files/links |

## Data separation

- Brand-generalization claims require eligible real ads with verified brand IDs and brand-disjoint splits. MAdVerse is the strongest candidate, subject to image-level provenance and duplicate checks.
- CGL, CGL v2, and CreatiDesign are layout/design sources. Do not mix them into brand-held-out evaluation.
- The current 28-image / 7-brand annotation file is pilot data. OCR and saliency boxes are proposals, not verified semantic ground truth.
- Do not commit raw images to Git. Commit source manifests, scripts, split IDs, annotation schemas, checksums, and metadata only unless redistribution is explicitly permitted.

## Acquisition

See scripts/download_public_datasets.py. It streams a bounded sample from supported Hugging Face datasets and writes images plus a JSONL provenance manifest locally. Review upstream terms first.

Every record should retain sample ID, source dataset/version/record ID, source URL if available, download timestamp, image SHA-256, dimensions, brand/category/language, rights status, split, and annotation status. The license of annotations does not automatically license underlying images.
