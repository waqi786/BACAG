# Dataset audit and annotation limitations

## Repository-observed assets (verified from Git tree on 2026-12-08)

The recursive Git tree for `research-rebuild-v2` contains:
- 43 PinkVector PNG files;
- 51 VintageRed PNG files;
- 94 tracked image files in total, with 93 unique byte contents;
- one exact duplicate pair: `VintageRed/5.png` and `VintageRed/5 - Copy.png` (same Git blob SHA);
- 97,355,621 bytes of tracked image data (about 92.9 MiB).

The PinkVector and VintageRed names do not establish that these are independent commercial brands or that each image is a distinct product. A spot-check shows distinct illustrative/advertising-style assets, but source provenance and product IDs remain unverified. Keep these collections as source/style assets, not as a product-disjoint brand dataset.

## MAdVerse-derived annotation file

File: `bacag_workspace/data/annotations/madverse_brand_annotations.json`.

The file contains 28 records across seven groups: Aashirvaad Atta (3), Adidas (4), Air India (1), Airtel (6), Casio Watches (5), Yes Bank (2), and Zomato (7). Its 28 source paths point into `bacag_workspace/data/raw/madverse_subset/`; none of those exact referenced image paths is present in the current Git tree.

A record contains a source `path`, generic `layout_boxes` with numeric x/y/w/h coordinates, and `text_regions` with OCR text, confidence, and coordinates. The observed records do not provide verified semantic classes for every box, such as product, logo, headline, price, or call-to-action. They also do not expose stable product IDs.

## Consequences

1. The 94 tracked image files are not 94 verified annotated advertisements.
2. Generic layout boxes cannot be reported as semantic product/logo/headline/CTA ground truth.
3. OCR text regions are noisy and include low-confidence recognition. OCR output is not verified copy ground truth.
4. The 28 MAdVerse annotation records cannot be used with the in-repository images until their exact source images are recovered.
5. Product-level leakage cannot be ruled out without source/product grouping metadata.
6. A random image split is not a defensible unseen-brand split.
7. The exact duplicate must be collapsed or retained only with an explicit duplicate-group marker.

## Required remediation

- Recover the exact 28 referenced MAdVerse images and preserve their original source IDs and brand metadata.
- Build a normalized manifest with source IDs, brand/style IDs, product IDs (when known), duplicate groups, dimensions, license/provenance, and annotation status.
- Deduplicate exact copies and inspect near-duplicates; log every exclusion.
- Add semantic region classes and verify a sample independently with two annotators.
- Keep OCR transcription confidence and human verification status as separate fields.
- Record image dimensions and convert all boxes consistently to normalized xyxy coordinates.
- Treat unknown product identity and unknown brand identity as unknown, not inferred.
- Keep PinkVector/VintageRed as source/style collections unless provenance confirms another interpretation.

## Current claim ceiling

The current in-repository assets can support a software prototype and exploratory qualitative analysis. They cannot yet support strong claims about semantic layout accuracy, broad unseen-brand generalization, or reliable product identity preservation. Those claims require verified annotations and a larger, more diverse set of independent brands/products.

See [DATASET_DISCOVERY_2026-12-08.md](DATASET_DISCOVERY_2026-12-08.md) for the external dataset inventory and recommended roles for PITA, CGL-Dataset v2, MAdVerse, and RF1M.
