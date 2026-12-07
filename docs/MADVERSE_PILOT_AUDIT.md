# MAdVerse pilot audit (legacy 28-record subset)

Audited from `bacag_workspace/data/annotations/madverse_brand_annotations.json` on 2026-12-08. Run `python scripts/audit_madverse_pilot.py` to regenerate the machine-readable report.

## Observed inventory

| Brand group in source JSON | Records | Generic layout boxes | OCR text regions |
|---|---:|---:|---:|
| Aashirvaad Atta | 3 | 297 | 122 |
| Adidas | 4 | 630 | 52 |
| Air India | 1 | 387 | 29 |
| Airtel | 6 | 872 | 157 |
| Casio Watches | 5 | 1,349 | 600 |
| Yes Bank | 2 | 119 | 172 |
| Zomato | 7 | 1,865 | 822 |
| **Total** | **28** | **5,519** | **1,954** |

The 1,954 OCR regions have mean confidence 0.568, median 0.631, 10th percentile 0.047, and 90th percentile 0.999. 820/1,954 (42.0%) are below 0.5 confidence; 1,251/1,954 (64.0%) are below 0.8. These are OCR engine confidence values, not calibrated probabilities of transcription correctness.

The 28 source paths point to `bacag_workspace/data/raw/madverse_subset/`; none of the referenced image files is tracked in the current repository tree. The source JSON has no stable product IDs and does not assign semantic labels to its generic layout boxes. The boxes have positive finite width/height in the JSON, but image-bound validation is impossible without the source images and dimensions.

## Research interpretation

This pilot is useful as a metadata/OCR/layout-proposal audit only. It is not a verified semantic-layout training set, product-disjoint few-shot benchmark, or independent brand-generalization test. Do not convert generic boxes into product/logo/headline/CTA labels by coordinate heuristics. OCR regions can seed a human review queue, but every gold text transcription and semantic class must be explicitly checked.

## Recovery route

The official [MAdVerse Zenodo record](https://zenodo.org/records/10657763) provides separate metadata JSON files and image archives. Its [official repository](https://github.com/Amruth-sagar/MAdVerse) documents the annotation/image releases. The acquisition script `scripts/acquire_madverse_metadata.py` downloads metadata first and verifies Zenodo checksums. Large image archives require an explicit confirmation flag; do not download the multi-GB full collection by default.

MAdVerse annotations are declared CC BY-NC 4.0, but the consortium does not own the underlying ad-image copyrights. Original source-site terms apply. Keep third-party images out of Git unless redistribution rights are explicit.


## Exact-source image recovery utility

After downloading an authorized MAdVerse archive outside Git and extracting it locally, run:

```bash
python scripts/reconcile_madverse_pilot.py --image-root /path/to/extracted/MAdVerse --output artifacts/dataset_audit/madverse_pilot_reconciliation.csv
```

The utility matches the 28 legacy paths by exact basename, hashes unique candidates, records image dimensions, and refuses to choose ambiguous collisions. A unique filename match is still provisional: it does not prove brand/product identity, source provenance, or image-use rights. Only after manual confirmation should these images enter the curated manifest.
