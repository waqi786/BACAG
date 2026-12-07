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


## Official annotation metadata acquired and reconciled

On 2026-12-08, the metadata-only GitHub Actions workflow successfully downloaded the official Zenodo `web_annot_j.json` (7,272,601 bytes) and `adgal_annot_j.json` (615,448 bytes), verifying the published checksums. The metadata contains 22,428 online/web records and 1,947 Advert Gallery records.

Observed metadata inventory (counts are records in these two JSON files, not downloaded image files):

| Metadata file | Records | Distinct leaf-label strings | Ad type: product | Ad type: brand |
|---|---:|---:|---:|---:|
| web_annot_j.json | 22,428 | 578 | 20,086 | 2,342 |
| adgal_annot_j.json | 1,947 | 165 | 1,755 | 192 |

The web metadata records 21,507 internet and 921 newspaper sources; the Advert Gallery metadata records 1,947 newspaper sources. The metadata includes source path, a three-level hierarchy, language, source type, and ad type. The 578/165 values are distinct leaf-label strings observed in the files; they must not be equated directly with the paper's reported 524 fine-grained brands without a taxonomy-normalization audit.

**Key reconciliation result:** all 28 legacy pilot image basenames match exactly one record in the official Advert Gallery metadata. All 28 matched rows have leaf labels consistent with their legacy JSON group names; all are marked English and newspaper-source, with 27 `product` and 1 `brand` ad types. This establishes a unique metadata-level source mapping for the pilot, not byte-level recovery of the images.

The matched metadata does not provide stable within-brand product IDs. Therefore it improves source provenance and label traceability but does not yet support product-disjoint 1/3/5-shot reference sampling. The image bytes are expected in the separate `Advert_Gallery.zip` archive (925.8 MB); that archive has not been downloaded into this repository. The metadata-only acquisition and reconciliation workflow stores no ad images in GitHub.

The reconciliation report and per-record CSV are generated by `scripts/audit_madverse_metadata.py` and uploaded as the artifact from [the metadata acquisition workflow](https://github.com/waqi786/BACAG/actions). The next data gate is checksum-verified local extraction of the 28 matching files, followed by image-byte hashes, dimensions, visual QA, and human semantic annotation.

### Pilot few-shot capacity ceiling

Based only on the 28 image counts per source group (not product identity), six of seven groups have at least two images for a nominal 1-shot-plus-query setup; four groups have at least four images for 3-shot-plus-query; and only two groups have at least six images for 5-shot-plus-query. These are arithmetic upper bounds, not valid BACAG few-shot episodes: there are no within-brand product IDs to prove that style shots are from distinct products, and there is no product-reference side-channel pair. The seven-group pilot is also too small for a credible unseen-brand generalization claim.


## Byte-level image verification completed (2026-12-08)

The dedicated GitHub Actions workflow completed successfully: [run 47935526714](https://github.com/waqi786/BACAG/actions/runs/47935526714). It downloaded the official `Advert_Gallery.zip` archive to an ephemeral runner, matched each legacy pilot record against both its unique official metadata row and unique archive member, decoded the image, verified its image structure, and computed SHA-256.

<badge>Verified source-image bytes</badge>

- 28/28 pilot images verified; 0 missing and 0 ambiguous archive matches.
- 28/28 hierarchy leaf labels agree with their legacy group names.
- Every image has a SHA-256 digest and decoded width/height.
- 7 legacy brand groups are represented.
- Product IDs remain unavailable; these are source-level brand groups, not verified distinct products.
- No raw images or source archive were uploaded to the artifact or committed to GitHub.

The checksum manifest is available as the `madverse-pilot-image-verification` artifact attached to [workflow run 47935526714](https://github.com/waqi786/BACAG/actions/runs/47935526714). The archive was processed ephemerally. This establishes source-image identity and integrity for the 28 pilot records; it does not establish human-verified semantic regions, image redistribution rights, or model performance.

### Few-shot evaluation restriction

The 28 verified images are spread across seven groups, but no stable within-brand product identity exists in the acquired metadata. Consequently, 1/3/5-shot evaluation can currently be described only as a limited brand-conditioned pilot; it cannot be reported as product-disjoint few-shot generalization. We need verified product IDs or a defensible manual product-cluster annotation before claiming that stronger setting.
