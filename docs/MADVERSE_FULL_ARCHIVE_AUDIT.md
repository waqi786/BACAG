# MAdVerse Advert Gallery: full archive integrity audit

**Audit date:** 2026-12-08  
**Source:** MAdVerse Zenodo record [10657763](https://zenodo.org/records/10657763)  
**Archive:** `Advert_Gallery.zip`, 925,833,220 bytes  
**Archive checksum reported by Zenodo:** `md5:35a199c4af815a9d8810cb3e3e0f575f`  
**Workflow:** [successful full archive audit](https://github.com/waqi786/BACAG/actions/runs/47938742081)

## 1. Integrity and reconciliation

| Check | Result |
|---|---:|
| Official annotation metadata records | 1,947 |
| Unique metadata paths | 1,947 |
| Image members in archive | 1,947 |
| Unique archive paths | 1,947 |
| Images decoded and verified | 1,947 |
| Missing archive paths | 0 |
| Ambiguous metadata paths | 0 |
| Ambiguous archive paths | 0 |
| Corrupt images | 0 |
| Archive images without metadata | 0 |
| Unique SHA-256 image contents | 1,940 |
| Exact duplicate content groups | 7 |
| Duplicate files beyond first copy | 7 |

The metadata path and archive member were compared using the normalized path below the `Advert_Gallery` root. Every one of the 1,947 rows has one unique metadata record and one unique archive member. Every image decoded successfully and has a recorded SHA-256, width, height, format, and mode.

## 2. Source hierarchy and composition

These counts describe the official source hierarchy labels, not a manually normalized taxonomy of real-world brands or products.

- 165 distinct leaf-label groups.
- 11 top-level categories.
- 36 subcategories.
- 1,947 total image records.
- Median images per leaf-label group: 7.
- 22 groups have only one image.
- 61 groups have fewer than five images.
- Largest group size: 36 images.

| Top-level category | Images |
|---|---:|
| Electronics | 464 |
| Vehicles | 458 |
| Body wear | 413 |
| Travel | 187 |
| Food | 169 |
| Financial institutions | 159 |
| Cosmetics | 39 |
| Drinks | 25 |
| Home essentials | 27 |
| Baby products | 2 |
| Sports | 4 |

| Source metadata field | Distribution |
|---|---:|
| English | 1,921 |
| Hindi | 21 |
| Gujarati | 4 |
| Telugu | 1 |
| Product-type ads | 1,755 |
| Brand-type ads | 192 |
| Newspaper source | 1,947 |

The corpus is strongly English-dominant (98.66%) and concentrated in electronics, vehicles, and body wear. The source hierarchy has 165 leaf labels, but some leaves describe specific product lines/models rather than corporate brands. Do not call all 165 labels independent brands without taxonomy normalization.

## 3. Exact duplicate content groups

SHA-256 identified seven pairs of byte-identical image files:

| Source group | Duplicate filenames |
|---|---|
| Dabur Red toothpaste | `428`, `431` |
| Ford cars | `430`, `431` |
| Intel laptops and computers | `405`, `406` |
| Samsung mobiles | `416`, `417` |
| Swiggy | `401`, `402` |
| Tanishq jewellery | `424`, `431` |
| Voltas air conditioners | `400`, `401` |

The full filenames and SHA-256 values are in the workflow's `image_manifest.csv`. Remove or group duplicate content before constructing train/validation/test splits. Near-duplicates are not covered by exact SHA-256 and require a separate perceptual/visual audit.

## 4. Research implications

1. The Advert Gallery archive is now integrity-verified end-to-end: 1,947/1,947 metadata records have a corresponding valid image.
2. After exact-duplicate grouping, there are 1,940 unique byte contents. This is not the same as 1,940 distinct ads or products; near-duplicates and campaign variants remain to be audited.
3. The 165 source leaf-label groups are highly imbalanced and cannot be treated as product IDs. Product identity remains unannotated.
4. The corpus is suitable for a source-grounded data-curation stage, but not yet a confirmatory semantic-layout benchmark. Product/logo/headline/body-copy/price/CTA labels still require human review.
5. The current 28-image pilot is a subset of this archive and has independently passed byte-level source verification.

## 5. Reproducibility and rights

The full 1,947-row image manifest, pilot checksum manifest, and summary JSON are attached to the [GitHub Actions run](https://github.com/waqi786/BACAG/actions/runs/47938742081). The workflow uploads metadata/checksum reports only. The source archive and original ad images were processed on an ephemeral runner and were not committed or uploaded.

MAdVerse annotation metadata terms do not transfer copyright in the underlying advertisement images. Source-image terms remain applicable. Do not redistribute the images or include them in a public release unless the relevant rights permit it.

## 6. Next data gates

- Normalize source hierarchy leaves into corporate brand vs product-line/model vs category labels.
- Detect near-duplicate campaign variants and create immutable duplicate groups.
- Curate product identity only where source evidence or human review supports it.
- Annotate semantic regions with independent annotator passes and adjudication.
- Freeze brand-disjoint and product-disjoint evaluation only after these identity labels exist.


## Taxonomy normalization queue

The archive workflow also generates `taxonomy_review.csv` with one row per source leaf label, image counts, distinct SHA-256 counts, and blank fields for candidate parent brand, entity type, normalized brand ID, evidence, reviewer, and notes. It deliberately assigns no corporate-brand mappings. This review queue is a prerequisite to defensible brand-disjoint splits; do not fill `normalized_brand_id` from filename-prefix guesses alone.


## Perceptual near-duplicate screening

The archive audit now also computes a 64-bit difference hash (dHash) and emits candidate image pairs at Hamming distance <= 4, excluding exact SHA-256 duplicates. This is a candidate-generation heuristic only: visually similar ad templates, repeated typography, or similar backgrounds can produce false positives. Every candidate must receive human visual review before duplicate grouping or exclusion. The next full archive workflow run will produce `near_duplicate_candidates.csv`; no near-duplicate count is claimed from the earlier exact-hash-only audit.


## Few-shot capacity upper bound (image counts only)

From the 165 source leaf-label groups, the number with enough image records for a nominal k-shot support set plus one query is:

| Nominal support size | Minimum images per group | Groups with enough images |
|---|---:|---:|
| 1-shot | 2 | 143 / 165 |
| 3-shot | 4 | 115 / 165 |
| 5-shot | 6 | 96 / 165 |

These are arithmetic upper bounds only. They are **not** valid product-disjoint episodes: the metadata does not identify distinct products, and some leaf labels are product models rather than corporate brands. The workflow now generates `fewshot_capacity.json` and explicitly marks product-disjoint evaluation invalid until product IDs are curated. See `scripts/audit_madverse_fewshot_capacity.py`.


## Image-level identity review sheet

The workflow now also creates `identity_review.csv`, one row per source image. It prepopulates only stable image IDs, source path, SHA-256, source hierarchy labels, and exact-duplicate group IDs. Corporate brand ID, product ID, campaign/near-duplicate group, split group, rights review, and reviewer evidence remain blank/pending. This is the required human curation input before any product-disjoint split can be generated.


## DINOv2-assisted product identity review proposals

The repository now includes `scripts/propose_product_identity_pairs.py`. After extracting the official Advert Gallery archive locally and creating `identity_review.csv`, it embeds the images with a frozen DINOv2 model and exports top-k within-source-leaf nearest-neighbour pairs for human review:

```bash
python scripts/propose_product_identity_pairs.py \
  --review-csv artifacts/madverse_archive_audit/identity_review.csv \
  --image-root /path/to/extracted_archive_root \
  --output artifacts/madverse_archive_audit/product_identity_candidates.csv \
  --model facebook/dinov2-base --top-k 10 --device cuda
```

The output contains image IDs, paths, SHA-256 values, source leaf labels, and DINOv2 similarity. It deliberately leaves `same_product_id`, normalized brand IDs, campaign groups, and review decisions blank. Similarity is only a retrieval aid: different views of one product may score low, while visually similar products may score high. A human must inspect the images and record source evidence before assigning product IDs or split groups. The script does not copy or upload source images.

### Pair-review protocol

Each candidate pair has separate reviewer-1 and reviewer-2 decisions and IDs, followed by an adjudicated decision. Allowed decisions are `same_product`, `different_product`, `same_campaign_different_product`, and `uncertain`. Definitive decisions require evidence; disagreements or overrides require an adjudicator. Product IDs are assigned only to adjudicated `same_product` pairs. The validator also checks transitive consistency so an image cannot be assigned to two different product IDs.

After review, validate the filled CSV before using it to build the canonical image-to-product mapping:

```bash
python scripts/validate_product_identity_reviews.py \
  --input artifacts/madverse_archive_audit/product_identity_candidates.csv \
  --output artifacts/madverse_archive_audit/product_identity_review_validation.json
```

A validated pair sheet is still not a complete dataset manifest. Consolidate adjudicated pair decisions into one image-level `normalized_brand_id`, `product_id`, and globally unique `split_group_id` per image, then run the manifest and split-capacity audits.


### Automated GitHub Actions run

The repository also has a manual/commit-triggered workflow at [`.github/workflows/propose-madverse-product-identities.yml`](../.github/workflows/propose-madverse-product-identities.yml). It downloads the official Advert Gallery archive, creates the metadata/image audit and identity review sheet, extracts images only on the ephemeral runner, computes DINOv2 candidate pairs, validates the blank two-reviewer schema, and uploads review CSV/JSON artifacts only. It does not commit or upload source images. The workflow may take a while because it downloads and processes the 925.8 MB archive and runs DINOv2 on CPU.
