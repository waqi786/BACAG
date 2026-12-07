# Dataset audit and annotation limitations

## Repository-observed assets

The current repository snapshot contains:
- 43 numbered PinkVector image files;
- 50 VintageRed image files, including a second file named `5 - Copy.png`;
- a MAdVerse-derived annotation JSON with 7 top-level groups and 28 image records.

The 93 design assets and 28 annotation records are not interchangeable datasets. Do not describe them as 93 annotated advertisements. The PinkVector and VintageRed directories appear to be design/style asset collections; their names alone do not establish that they are commercial brands or that each image is a distinct brand identity.

## Annotation schema observed

A record contains a source `path`, `layout_boxes` with numeric x/y/w/h coordinates, and `text_regions` with OCR text, confidence, and coordinates. The observed records do not provide verified semantic classes for each box, such as product, logo, headline, price, or call-to-action. They also do not expose a stable product ID in the inspected example.

Consequences:
1. Generic layout boxes cannot be reported as semantic product/logo/headline/CTA ground truth.
2. OCR text regions are noisy and include low-confidence recognition. OCR output is not verified copy ground truth.
3. Saliency-derived regions are not substitutes for semantic object annotations.
4. Product-level leakage cannot be ruled out without source/product grouping metadata.
5. A random image split is not a defensible unseen-brand split.

## Required remediation

- Build a normalized manifest with source IDs, brand/style IDs, product IDs (when known), duplicate groups, dimensions, license/provenance, and annotation status.
- Deduplicate exact copies and inspect near-duplicates; log every exclusion.
- Add semantic region classes and verify a sample independently with two annotators.
- Keep OCR transcription confidence and human verification status as separate fields.
- Record image dimensions and convert all boxes consistently to normalized xyxy coordinates.
- Treat unknown product identity and unknown brand identity as unknown, not inferred.
- Keep PinkVector/VintageRed as source/style collections unless provenance confirms another interpretation.

## Current claim ceiling

The present data can support a software prototype and exploratory qualitative analysis. It cannot yet support strong claims about semantic layout accuracy, broad unseen-brand generalization, or reliable product identity preservation. Those claims require verified annotations and a larger, more diverse set of independent brands/products.
