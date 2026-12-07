# BACAG semantic annotation guidelines v1.1

This protocol is aligned with `schemas/semantic_annotations.schema.json` and `scripts/validate_annotations.py`. The target is one canonical region per semantic class per advertisement; the current planner is not a multi-instance detector.

## Semantic classes

- `product`: primary product/package being promoted. If several products appear, annotate the visually dominant promoted product; mark ambiguity when no primary product can be established.
- `logo`: explicit graphical brand mark or wordmark. Do not box every ordinary brand-name mention.
- `headline`: primary headline or slogan, not all text in the design.
- `body_copy`: supporting explanatory, descriptive, disclaimer, or legal text. This class replaces the older `body_text` label.
- `price`: explicit price, discount amount, or offer value when visibly presented as a price.
- `call_to_action`: action-oriented button, URL, phone number, QR prompt, or explicit action phrase.
- `background`: the main background region only when the annotation task explicitly includes it.
- `other`: a visible semantic element outside the supported classes; exclude it from the seven-class planner target.

One canonical box per class is supported by the current planner. For multiple text fragments that form one semantic block, use a single enclosing box. Do not merge unrelated product instances or separate CTAs merely to satisfy the schema; mark the image as requiring adjudication or exclude it from single-box planner evaluation.

## Coordinates and geometry

Use normalized `bbox_xyxy_norm = [x1, y1, x2, y2]` coordinates in the range [0,1], with the origin at the top-left. Require finite values and strict geometry: `0 <= x1 < x2 <= 1` and `0 <= y1 < y2 <= 1`. Preserve original pixel width and height. Do not mix xywh and xyxy formats.

## Image-level fields

The canonical JSONL schema uses `image_id`, `image_path`, `image_width`, `image_height`, `annotator_id`, `verification`, `regions`, and optional `brand_id`, `product_id`, `source_dataset`, and `source_image_id`. Keep the source-to-image mapping and SHA-256 in the separate provenance manifest. Leave product IDs blank unless supported by source evidence or documented human review.

## Region-level fields

Each region has a stable `region_id`, one supported `class`, normalized xyxy box, optional visible text, and its own verification state. OCR-derived text must not be labelled human-verified. The region's `verification` field must distinguish `unverified`, `single_annotator`, `double_annotated`, `double_annotator_agreement`, and `adjudicated`.

## Annotation and review workflow

1. Preserve OCR, saliency, and detector outputs as noisy proposals with source and model provenance.
2. Annotators inspect the original full-resolution image and independently verify each proposed region; proposals are not ground truth.
3. Store independent annotator passes separately, with annotator ID, before adjudication. Do not overwrite disagreements.
4. Double-annotate at least 20% of train/validation images and 100% of the final held-out evaluation images.
5. Adjudicate disagreements and retain the original annotations plus a reasoned resolution.
6. Record which classes were completely reviewed in `complete_classes`. A missing region is not evidence of absence unless that class was explicitly reviewed.
7. Report class-wise box agreement and text agreement separately. Report annotator counts and adjudication rates.

## Quality control and split safety

- Verify image dimensions and SHA-256 against the source manifest.
- Require evidence for brand identity; do not infer it from a folder name alone.
- Do not conflate logo with product packaging or ordinary text.
- Distinguish headline and CTA by meaning, not OCR confidence or text size alone.
- Resolve exact and near duplicates before splitting; keep derivatives of the same source image in one split group.
- Do not use held-out test brands in training, validation, reference banks, prompts, threshold selection, or checkpoint selection.
- Human semantic annotation and image integrity are separate validation dimensions.

## MAdVerse pilot status

The 28 pilot source images have been matched to official MAdVerse Advert Gallery metadata and byte-verified with SHA-256. Their existing OCR/layout boxes remain unverified proposals. The source hierarchy supplies a brand-level label but not stable within-brand product IDs. The pilot is therefore useful for pipeline development and annotation protocol testing, not for confirmatory product-disjoint few-shot or broad unseen-brand claims.


## Independent annotator review records

Store independent passes using `schemas/annotation_review.schema.json`, one JSONL record per image and annotator. Each pass must have a unique `review_id`, annotator ID, explicit `complete_classes`, and independently drawn regions. Keep these raw passes immutable. Generate agreement summaries with:

```bash
python scripts/validate_annotation_reviews.py --reviews bacag_workspace/data/annotations/independent_reviews.jsonl --output bacag_workspace/data/annotations/annotation_agreement.json --require-double
```

The report separates class-presence agreement, bounding-box IoU when both annotators mark the class present, and exact text agreement. It does not adjudicate labels. Create the canonical training JSONL only after human adjudication, and record the final verification state there. Do not claim inter-annotator agreement until real independent review records exist.
