# BACAG: Experimental Protocol (Pre-Registration)

## Scope and claim boundary

BACAG is evaluated as a system for few-shot brand-conditioned advertisement composition. The central claim is not that a diffusion model can make attractive images; it is that explicit brand, product-identity, semantic-layout, and text constraints improve measurable advertisement fidelity over matched alternatives.

No performance claim is valid until the corresponding experiment has been run from a clean environment, with fixed data splits, saved predictions, and complete configuration. Existing notebook outputs are exploratory and must not be mixed with new confirmatory runs.

## 1. Data governance and unit of analysis

Create a manifest with one row per image and at least these columns:

- `image_path`: path relative to the dataset root
- `brand_id`: normalized brand/style identity
- `product_id`: stable product identity, if available
- `source_dataset`: original dataset/source
- `source_image_id`: original unique ID
- `split_group`: identity used to prevent near-duplicate leakage
- `license_status`: documented usage status
- `annotation_status`: whether semantic boxes and text have been verified

Do not silently discard malformed files. Every excluded row must have a reason in an exclusion log. Deduplicate exact hashes and inspect near-duplicates. Keep a record of dataset version, source URL, license, and retrieval date.

The current 28 manually annotated records across seven groups are a pilot set, not sufficient evidence for broad cross-brand generalization. Expand and independently verify annotations before confirmatory evaluation. Do not label synthetic, template, or style groups as commercial brands unless that identity is supported by the source.

## 2. Annotation protocol

Annotate each visible region with a semantic class: `product`, `logo`, `headline`, `body_copy`, `price`, `call_to_action`, or `background`. Use normalized `[x_min, y_min, x_max, y_max]` coordinates in [0,1]. Store exact visible text separately, including an explicit empty value when text is absent.

Each record should include `complete_classes`: classes explicitly reviewed for both presence and absence. A class with a region box is positive; a class in `complete_classes` without a box is a verified negative; all other classes are unknown and must be masked from presence loss and precision/recall. Two annotators independently label a subset. Report per-class box agreement (IoU) and text transcription agreement; adjudicate disagreements. Saliency regions and generic OCR boxes are not semantic ground truth. Never infer a logo box from a saliency map.

## 3. Splits and few-shot protocol

Use the dedicated [reference-conditioned split contract](REFERENCE_SPLIT_CONTRACT.md). Every product receives one source group in a partition-specific support pool (`train_support`, `validation_support`, `test_support`, or `heldout_support)); all remaining source groups for that product belong to exactly one target partition. These support pools are isolated: validation/test references are never exposed to training as conditioning inputs. Product IDs are disjoint across train/validation/test targets, and globally unique source/near-duplicate groups never cross partitions.

BACAG has two independent reference roles, both drawn from `support`:
- **Brand-style support:** same brand, different product IDs from the query; the exact 1/3/5-shot count refers only to these images.
- **Product-identity reference:** a separate, adjudicated product-region crop from the same query product.

Support images are conditioning inputs only and are never target images in training, validation, or test. Each partition has its own support pool, preventing cross-partition reference exposure. The product-reference crop must be derived from an independently adjudicated semantic product box; full reference advertisements are prohibited in the product-identity stream. This tests product-unseen generation conditioned on a product reference, not generation without a product reference.

### A. Seen-brand composition
For each brand, assign at least (max(3,k+1)) products to each target partition by default, so each isolated support pool contains enough distinct products to provide (k) brand-style references for every query. Every product's support view is separate from its target views. Brand-style references are sampled from the support pool using distinct product IDs other than the query product. Use 1/3/5-shot episodes and report actual query-product counts per brand.

### B. Unseen-brand few-shot evaluation
Hold out complete brands from base-model fitting and hyperparameter selection. For each held-out product, reserve one `heldout_support` source group and use the remaining independent groups as held-out query targets. The `heldout_support` pool supplies both the same-product crop and k brand-style references from other products. Support images must never enter gradient training or model selection.

Report seen-brand and unseen-brand results separately, including per-brand metrics and macro-averages. With only a small number of independent brands/products, uncertainty and broad generalization claims remain weak; expand coverage before making such claims.
## 4. Baselines

All baselines must receive the same query prompts, product references, resolution, sampling budget, and test images where applicable:

1. Prompt-only renderer.
2. Product-reference-only renderer.
3. Brand-reference-only renderer.
4. Brand + product conditioning without semantic layout.
5. Semantic layout conditioning without brand conditioning.
6. Full BACAG.
7. Strong relevant published baseline, only after its official implementation, weights, preprocessing, and license are verified.

Record commit, checkpoint, inference settings, GPU, runtime, and failure rate for every baseline. A repository being cloned is not a baseline result. Do not compare scores from different test sets.

## 5. Metrics

Report each metric independently; do not collapse them into an arbitrary single score.

- **Brand consistency:** frozen, independently selected visual embedding similarity and/or brand retrieval accuracy. State encoder and calibration; avoid using the trained encoder as both objective and sole evaluator.
- **Product identity:** product retrieval accuracy and embedding similarity against held-out product references; include human pairwise identity checks.
- **Layout:** per-class IoU, center/size error, and class-wise precision/recall/F1 at predeclared presence and IoU thresholds. Include only explicitly reviewed class-presence labels; do not treat unannotated classes as absent.
- **Text:** OCR exact-match rate, normalized edit distance, CER, and WER on regions where text is expected. Report OCR engine and language support.
- **Human evaluation:** blinded randomized pairwise comparisons for brand fidelity, product fidelity, layout correctness, text correctness, and overall preference. Report annotator count, agreement, confidence intervals, and sampling procedure.
- **Efficiency:** peak GPU memory, wall-clock latency, parameter count, and failure rate under fixed hardware/settings.

Aesthetic preference is supplementary and cannot substitute for product, brand, text, or layout fidelity.

## 6. Statistical analysis

Use paired comparisons on identical query items. Report mean, standard deviation, sample count, and 95% bootstrap confidence intervals with resampling at the independent unit: brand clusters for cross-brand claims and product clusters for product-level claims. The layout evaluator supports image-, brand-, and product-cluster bootstrap; select and report the unit that matches the claim, and report the number of independent clusters supporting each class. Predefine primary outcomes. Correct for multiple comparisons when testing multiple baselines/metrics. Do not treat repeated seeds on the same tiny dataset as independent brands.

## 7. Ablations

Train and evaluate each ablation from scratch with the same split and training budget:

- Full model
- Without brand conditioning
- Without product conditioning
- Without semantic layout planner
- Without text conditioning
- Without identity-preservation objective

A removed component must truly be bypassed in both training and inference. Never substitute a zero metric for a disabled metric and average the remaining metrics into a composite score. Report only metrics that remain meaningful for that ablation.

## 8. Reproducibility artifacts

Release or archive: data manifest (subject to license), annotation schema, split files, config, exact commands, environment lockfile, random seeds, model/checkpoint identifiers, logs, generated samples, raw predictions, metric scripts, and exclusion/failure logs. Every paper table must be reproducible from saved raw prediction files.

## 9. Stop/go criteria

Do not proceed to a strong paper claim if:
- test images or held-out brand references leak into training/evaluation encoders;
- semantic annotations are not verified;
- a baseline has not actually been run;
- the renderer does not receive the conditioning claimed in the method;
- the loss gradient does not reach the parameters it is claimed to optimize;
- results cannot be regenerated from a clean run.

A smaller, correct result is preferable to a large but invalid number.


## 10. Multi-shot and seed execution contract

For each query, generate fixed 1-, 3-, and 5-shot brand-style support manifests.
The selected brand references must represent distinct products and exclude the
query product ID. Keep the one same-product product-reference image in its own
column and encoder path. Reuse byte-identical train/validation/test manifests
across seeds; record SHA-256 hashes of every manifest and annotation file.
Use separate output/checkpoint directories per seed and never resume one seed
from another seed's checkpoint.

The semantic planner's presence head is trained only on reviewed presence
labels. Positive classes are those with verified boxes; negative classes must
be explicitly included in `complete_classes`. Unknown classes are masked.
Class-wise precision/recall require prediction records for each reviewed
image/class and a declared presence threshold and IoU threshold. Bootstrap
confidence intervals must resample the independent unit matching the claim
(image, brand, or product), not individual boxes. The prediction export includes
brand and product IDs so the evaluator can perform brand/product-cluster
resampling.

For the renderer, audit gradients for diffusion, product-identity and
brand-identity losses independently. Each must yield finite, non-zero gradients
to the intended trainable renderer parameters. Save model, optimizer, RNG state,
seed, and checkpoint schema. A smoke test is a gate, not a substitute for full
multi-seed training.
