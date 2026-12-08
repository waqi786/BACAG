# Owner-supplied 10-brand dataset: inventory and handling

**What was received.** `Dataset.zip` (about 90 MB), received 2026-12-08. It holds 10 folders, `Brand1` to `Brand10`, with 217 images in total (190 JPEG, 23 PNG, 3 WEBP, 1 AVIF). Image sizes range from 168 to 2567 px on the shorter side. There is one exact duplicate pair (`Brand7/3.jpg` and `Brand7/21.jpg`). There is no licence file, no label file, and no provenance note inside the zip.

**What the images are.** A visual check of a sample from each brand shows commercial advertisements from well-known consumer brands. The visible brands include Coca-Cola, Nike, McDonald's, Dove, Pepsi, Adidas, Samsung, Amazon, Jazz and Foodpanda. These images are copyrighted advertising works and carry trademarks. The proposal (section 20) already names this risk.

**Handling decision (default, applied in this repository).**
1. The image files are not committed to GitHub. The repository is public, and redistributing commercial ads and trademarks there is not acceptable without a licence. `.gitignore` now excludes `bacag_workspace/data/brand10/`.
2. Only the inventory is committed: `manifests/brand10_inventory.jsonl`. It lists each file's sample ID, brand folder, original name, SHA-256 hash, size, and format. It contains no image content.
3. Every row is marked `rights_review_status: pending` and `annotation_status: unannotated`. The validator reports these as warnings, and no row can enter an experiment until both are cleared.
4. Images stay on private storage (a private Kaggle dataset or the HPC workspace) and are referenced by path.

**What the author must answer before any use in the paper.**
- Who created these images, and under what licence or permission were they collected? If they are scraped brand advertising, they cannot be used for a published benchmark without the brands' permission or an equivalent licence.
- If the images are the author's own design work, say so with evidence (source files, creation records).
- If the answer is unclear, the paper should use only licensed or public-domain sources, such as the MAdVerse subset with its licence terms, or a synthetic brand set, and this folder should be used for internal debugging only.

**Gaps still open in the manifest.**
- `product_id` and `split_group` are empty. They need human labelling, and filenames must not be used to infer them.
- Brand 7 has one exact duplicate. Keep one copy in any split, and record the removed row.
- Brand 8 has only 13 images and Brand 10 has 14. Check that these meet the 1-shot, 3-shot and 5-shot support needs, with product-disjoint targets left over.

**Other finding from this check.** `scripts/validate_manifest.py` reads JSON Lines, while `configs/pipeline.json` points at `bacag_workspace/data/curated_manifest.csv` (CSV). The two formats do not match, so the pipeline's data gate and the validator cannot both read the same file. This must be fixed before a curated manifest is used. It is a code change, not a data issue.
