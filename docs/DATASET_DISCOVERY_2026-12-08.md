# BACAG dataset discovery and acquisition plan

**Audit date:** 2026-12-08  
**Audited revision:** `research-rebuild-v2` at `b7a9948f8aa50fce3f81e50ba7541321f01bba5f`

This document separates assets already committed to BACAG from external datasets that can potentially support distinct parts of the research. It is an inventory and acquisition plan, not a claim that all sources have been downloaded, licensed for redistribution, or used in experiments.

## 1. Assets already in the BACAG Git tree

A recursive Git tree inspection found the following files under `Original Paper Datasets/`:

| Collection | Git-tracked PNG files | Notes |
|---|---:|---|
| PinkVector | 43 | Numbered image assets |
| VintageRed | 51 | Includes `5.png` and `5 - Copy.png` |
| **Total** | **94** | **93 unique byte contents** |

The files total 97,355,621 bytes (about 92.9 MiB). The two VintageRed files `5.png` and `5 - Copy.png` have the same Git blob SHA and are exact duplicates. Count one canonical image for content-level analyses and retain the duplicate relationship in the audit manifest.

A visual spot-check showed that PinkVector includes an illustrated donation-themed graphic and VintageRed includes a stylized retro advertising image carrying the VintageRed wordmark. These folder names and visual examples do not establish independent commercial brands, product identities, or a product-disjoint reference set. Treat the folders as source/style collections until provenance establishes more.

**Current use:** suitable for a source-asset inspection, a small qualitative demonstration, and a data-pipeline test. Not enough by itself for confirmatory few-shot brand generalization, product-identity preservation, or a broad semantic-layout benchmark.

## 2. MAdVerse-derived annotation file already in BACAG

File: `bacag_workspace/data/annotations/madverse_brand_annotations.json`

The JSON contains 28 records grouped under seven names:

| Group | Records |
|---|---:|
| Aashirvaad Atta | 3 |
| Adidas | 4 |
| Air India | 1 |
| Airtel | 6 |
| Casio Watches | 5 |
| Yes Bank | 2 |
| Zomato | 7 |
| **Total** | **28** |

The records contain source paths, generic `layout_boxes`, and OCR `text_regions`. The 28 referenced image paths point into `bacag_workspace/data/raw/madverse_subset/`; none of those exact image paths is present in the current Git tree. The records do not supply stable product IDs or verified semantic classes for every box. OCR strings/confidences are not human-verified text ground truth.

**Current use:** keep as a provenance/annotation pilot. Do not silently pair these records with unrelated PinkVector/VintageRed files. Recover the exact source images and their source metadata before using these annotations in training or evaluation.

## 3. External datasets found and their proper BACAG roles

### A. PITA — closest product-centric advertising source

- GitHub: https://github.com/alimama-creative/PITA-dataset
- Dataset access: Alibaba Tianchi link in the repository README.
- Reported size: 38,017 records, including a 1,000-image test set.
- Reported fields: original advertisement, product mask, foreground/background prompts, and graphic/non-graphic layout boxes. Graphic elements include logo, tagline, and underlay.
- Why it matters: closest match to product-centric ad composition and product-mask/layout supervision.
- Limitations: access is through Tianchi rather than the Git repository; brand identity and repeated-SKU/product grouping must be checked in the actual metadata before claiming product-disjoint or brand few-shot evaluation. Do not assume that every row has a reusable brand/product identity.
- Terms: verify the dataset's own access and research-use terms before downloading or redistributing.

### B. CGL-Dataset v2 — layout supervision, not brand identity

- Hugging Face: https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset-v2
- GitHub loader: https://github.com/shunk031/huggingface-datasets_CGL-Dataset-v2
- The default configuration is approximately 7.1 GB and has 60,548 train and 1,035 test examples.
- The `ralf-style` configuration is approximately 37.9 GB and has 48,438 train, 6,055 validation, 6,055 test, and 1,035 no-annotation examples.
- The data card describes poster images and layout annotations for elements such as logos, text, underlays, embellishments, and highlighted text.
- Why it matters: useful for layout-planner pretraining or controlled layout comparisons.
- Limitations: does not by itself provide reliable brand IDs or same-product reference groups. The dataset card's license metadata is not specified; resolve upstream terms before use. Keep its train/test split intact and do not merge its test data into BACAG training.

### C. MAdVerse — brand/category coverage and brand-style support

- Official GitHub: https://github.com/Amruth-sagar/MAdVerse
- Zenodo: https://zenodo.org/records/10657763
- Reported size: 50,000+ multilingual ads, 11 categories, 51 subcategories, and 524 fine-grained brands.
- Zenodo lists 18.2 GB of files.
- Why it matters: strongest candidate found for broad brand-level reference coverage and brand-held-out evaluation, provided source image IDs and grouping can be recovered.
- Limitations: the dataset terms state that the consortium does not own the underlying images; users must comply with original source terms. The dataset is intended for non-commercial use. Product IDs and product-disjoint support/query partitions must be audited, not inferred from brand labels alone.
- Acquisition: the official Zenodo record exposes multiple archives and separate annotation JSON files. Download only the necessary archive(s) after matching the annotation source fields to the image source; the complete release is large.

### D. Reliable_AD / RF1M — auxiliary reliability evaluation

- Official GitHub: https://github.com/JD-GenX/Reliable_AD
- Reported RF1M size: over one million generated advertising images with human feedback labels.
- Why it matters: potential auxiliary benchmark for ad suitability/reliability and failure analysis.
- Limitations: its primary task is judging generated-ad availability/quality, not brand-specific few-shot reference conditioning or semantic layout planning. JD.com states academic-research-only use; commercial use requires authorization. Keep this as a separate quality-evaluation track.

### E. Smaller/conditional sources

- MAdVerse-SDXL data: https://huggingface.co/datasets/PavaniKadari/madverse-sdxl-data — approximately 2,000 image/text rows and 1.97 GB. Treat as generated image-caption data, not as verified original MAdVerse brand/product ground truth.
- PosterDNA: https://huggingface.co/datasets/creative-graphic-design/PosterDNA — reported 100,000 training and 1,000 test examples, but upstream archives are password-protected and require authorization. Do not build the pipeline around it until access is granted.
- AutoPP1M: https://github.com/JD-GenX/AutoPP — product-poster generation/optimization data with access passwords and research-only terms. A candidate for future comparison, not an immediately open drop-in benchmark.

## 4. Recommended multi-source research design

Do not concatenate all images into one undifferentiated dataset. Use separate, claim-aligned tracks:

1. **Layout planner:** use CGL-Dataset v2 and/or PITA layout annotations after schema mapping. Report dataset-specific results and preserve original splits.
2. **Product-centric rendering:** prioritize PITA because it includes product masks and product-centric prompts. First establish whether the metadata contains stable product/source IDs.
3. **Brand-style few-shot:** use MAdVerse only after recovering its source images, brand metadata, source IDs, and any available product grouping. Hold out complete brands for the unseen-brand protocol.
4. **Reliability/quality:** use RF1M as a separate auxiliary task; do not treat its labels as brand or layout annotations.
5. **BACAG in-repository assets:** keep PinkVector and VintageRed as a small qualitative/style pilot unless their original source and identity provenance can be documented.

A valid BACAG query requires independent evidence for: (i) a query target, (ii) 1/3/5 brand-style references from distinct products and excluding the query product, and (iii) a separate same-product reference image. If any identity field is absent, mark that experiment condition as not evaluable; do not infer identity from filenames or image similarity alone.

## 5. Acquisition and execution gates

- Record dataset version, source URL, retrieval date, license/terms, archive checksum, and file-level SHA-256.
- Download data to a workspace outside Git; do not commit large datasets or copyrighted images to BACAG.
- Build a manifest with source image ID, brand ID, product ID, duplicate group, source group, split, annotation status, and license status.
- Preserve official test sets. Deduplicate and group before creating any additional split.
- Map annotation taxonomies explicitly; do not relabel generic OCR/layout boxes as verified BACAG semantic classes.
- Run the existing image-integrity and manifest audits before training.
- Start with a small, authorized single-GPU smoke test; only then run pre-registered seeds and baselines.

## 6. Current evidence boundary

The Git-tree inventory is verified. The external dataset sizes and descriptions above are taken from their public project/dataset pages. The MAdVerse Advert Gallery archive has now been downloaded ephemerally and integrity-audited as described above. No new semantic annotations or product identities have yet been independently adjudicated, no source-image redistribution rights are established by the audit, and no GPU training or confirmatory BACAG performance metric has been run. These sources improve the acquisition path but do not constitute BACAG experimental results.


## 7. MAdVerse Advert Gallery archive audit completed (2026-12-08)

A GitHub Actions workflow downloaded the official Advert Gallery archive ephemerally and verified the image archive against its metadata:
- 1,947 metadata records and 1,947 archive image members matched exactly.
- 0 missing, ambiguous, or corrupt image files.
- 1,940 unique SHA-256 contents and 7 exact duplicate pairs.
- 167 perceptual-hash near-duplicate candidate pairs excluding exact duplicates; these remain visual-review candidates.
- The metadata hierarchy contains 165 source leaf-label groups across 11 categories and 36 subcategories. These are source taxonomy labels, not necessarily normalized corporate brands or product lines.

A DINOv2-base CPU workflow embedded all 1,947 images and produced 11,270 unique nearest-neighbour candidate pairs in the unrestricted top-10 run. The summary explicitly records zero automatic identity assignments. All 11,270 pairs are pending human adjudication. A subsequent workflow revision applies a cosine-similarity >= 0.95 threshold only to prioritize a smaller manual review queue. Filtering the unrestricted candidate artifact yields 263 priority pairs. The threshold is not a calibrated identity probability and does not assign product IDs.

The review artifact is available from GitHub Actions run [48015638362](https://github.com/waqi786/BACAG/actions/runs/48015638362). It contains image manifests, duplicate candidates, and reviewer CSVs—not the source images. The raw archive was not committed to the repository or uploaded as an artifact.

This is an important source-integrity and candidate-retrieval milestone, but it does not establish gold product identities, independent semantic boxes, license clearance for redistribution, or a valid product-disjoint benchmark. See [the two-reviewer identity review guide](MADVERSE_IDENTITY_REVIEW_GUIDE.md).
