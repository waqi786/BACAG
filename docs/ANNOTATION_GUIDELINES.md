# BACAG semantic annotation guidelines v1

## Classes

- product: focal product or package whose identity must be preserved.
- headline: main promotional headline or slogan.
- body_text: supporting descriptive or legal copy.
- logo: explicit brand mark or wordmark, not every brand-name mention.
- cta: action-oriented call to action such as button, URL, phone, QR prompt, or action phrase.
- decoration: non-semantic shapes, badges, frames, and ornaments.
- background: background region when explicitly annotated.

Use one primary class per region. Use ambiguous with an explanation when uncertain.

## Coordinates

Store normalized xywh coordinates in [0,1]. x and width are divided by image width; y and height by image height. Require finite values, positive width/height, and x+w <= 1 and y+h <= 1. Preserve original pixel dimensions.

## Image-level fields

sample_id, source_dataset, source_record_id, source_url, source_version, image_sha256, width, height, brand_id (nullable), brand_name (nullable), product_category, subcategory, language, rights_review_status, split, annotation_status.

## Element-level fields

element_id, class, bbox_xywh_norm, text (nullable), text_source (human / ocr_unverified / not_applicable), visibility (visible / partial / absent / uncertain), annotator_id, review_status, confidence (optional).

## Workflow

1. Preserve OCR, saliency, and detector outputs as noisy proposals with provenance.
2. Annotators independently label semantic regions without seeing each other's work.
3. Double-annotate at least 20% of the train/validation pool and 100% of the final held-out evaluation subset.
4. Adjudicate disagreements and preserve both original annotations plus the reason.
5. Report class-wise box IoU agreement and text agreement separately.
6. Record missing, occluded, overlapping, and ambiguous elements explicitly.
7. Keep unreviewed, proposal, verified, and adjudicated states distinct.

## Quality control

Validate box geometry; require evidence for brand identity; do not conflate logo and product; distinguish headline and CTA by meaning; group exact/near duplicates before splitting; and prevent test-brand data from influencing training, feature banks, prompts, or checkpoint selection.

## Pilot warning

The existing MAdVerse JSON contains OCR text regions and numerous layout boxes. Do not assume these are semantic product/headline/logo/CTA boxes. The 28-image / 7-brand pilot remains exploratory until manually inspected under this protocol.
