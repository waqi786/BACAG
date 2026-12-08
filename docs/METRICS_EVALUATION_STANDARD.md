# BACAG: Metrics, Evaluation, and Evidence Standard

**Purpose:** make every paper claim traceable to a metric, an independent evaluation unit, a frozen protocol, and an archived artifact. This is an evaluation contract, not a report of completed experiments.

## 1. Claim-to-evidence map

| Claim | Primary endpoint | Required comparator | Independent unit | Mandatory audit |
|---|---|---|---|---|
| Brand consistency | brand-gallery Recall@1 and mAP on brand/logo crops | prompt-only, 1-shot, mean-pool, learned set aggregation | brand | support-product leakage, hard negatives |
| Exact product preservation | product-gallery Recall@1; human exact-product match | product-only, brand-only, mixed-reference | product | crop/mask validity, same-product support provenance |
| Layout control | class-wise IoU/mIoU and presence macro-F1 | class-prior, prompt-only, predicted layout, oracle layout | source group; brand for unseen-brand claim | unknown labels masked; raw and constrained outputs |
| Text correctness | exact-string rate, character error rate (CER), word error rate (WER) | diffusion text, compositor, hybrid | query/source group | OCR engine/version, Unicode normalization, exact target copy |
| Spatial relations | constraint violation rate and region overlap | no-layout and oracle-layout diagnostic | source group | pre/post correction values |
| Perceived quality | blinded paired preference, realism, brand fit, readability | all executable matched baselines | evaluator and query, clustered analysis | randomized order, evaluator blinding, agreement |
| Diversity | pairwise LPIPS / feature distance across fixed seeds | all methods at same seed budget | prompt/query | fixed seed list; quality-diversity trade-off |
| Efficiency | median/p95 latency, peak VRAM, failure rate | same hardware, resolution and steps | generation attempt | warm-up, synchronized timing, failed-run denominator |

Never collapse these dimensions into one unvalidated scalar. A method can improve fidelity while harming aesthetics or latency; report the profile and Pareto trade-offs.

## 2. Exact metric definitions

### Brand and product retrieval
- Build a frozen retrieval gallery containing the correct identity and hard negatives from the same broad product category.
- Extract embeddings from the relevant crop/mask, not only the full creative. Report Recall@1, Recall@5, mean average precision, gallery size, number of identities, and per-identity support.
- Freeze evaluator checkpoint, preprocessing, crop rule, and gallery before opening test outputs. Do not use the same trainable encoder as the sole evaluator for the objective it optimized.
- Also report a support-copy audit: nearest training/support creative similarity and exact/near-duplicate matches.

### Layout
- Per class: presence precision/recall/F1, box IoU, GIoU, normalized center error, width/height error, and class support.
- Macro-average over evaluable classes; publish per-class values and denominators.
- Unreviewed/unknown classes are masked. Only explicit reviewed-absent annotations count as negatives.
- Report both raw planner output and post-constraint output. The latter must not conceal planner failures.

### Text
- Exact-string rate is the fraction of evaluated text fields whose OCR-normalized output exactly matches the supplied target string. Publish both strict Unicode and declared normalized variants.
- CER = Levenshtein(character edits, including insertions/deletions/substitutions) / number of reference characters. WER uses whitespace-tokenized words and the same edit-distance convention.
- Report headline/body/price/CTA separately, OCR failure rate, empty-output rate, and number of text fields. OCR confidence is diagnostic, not proof of correctness.
- Since the compositor receives exact strings, distinguish **copy-input preservation** from **rendered-image OCR recovery**. The former is a software contract; the latter is an image-level evaluation.

### Relations and visual quality
- Define each constraint before evaluation (e.g. text safe margin, product-text overlap, logo visibility, reading-order constraints). Report violation counts and rates per constraint.
- Human ratings must use randomized, blinded, balanced pairwise comparisons. Report number of raters, items, rating scale, inter-rater agreement, exclusions, and confidence intervals. Do not infer perceived aesthetics from CLIP alone.
- FID/KID are optional distributional diagnostics only when test-set size and sampling protocol are defensible. Never report them on a tiny pilot as decisive evidence.

### Diversity and efficiency
- Generate the same number of outputs per query with predeclared seeds. Report within-query pairwise LPIPS and a frozen feature-space diversity measure, alongside fidelity and failure rate.
- Measure median/p95 wall-clock latency, peak GPU memory, model/checkpoint size, trainable parameters, and failure categories on the same hardware and settings.

## 3. Matched comparison protocol
1. Freeze query IDs, target partition, allowed references, copy, scene brief, aspect ratio, output resolution, seed list, sampler, inference steps, guidance, and generation budget.
2. Give every baseline the same information. If a baseline cannot consume a condition, document the limitation and do not silently provide privileged inputs.
3. Separate deployable predicted-layout results from oracle-layout diagnostics. Oracle layout is an upper bound only.
4. Run at least three independent training seeds where training is stochastic; run fixed support resamples for 1/3/5-shot settings. Keep data split and test queries identical.
5. Record model commit/checkpoint hash, config, environment, evaluator version, and per-attempt status. Failed generations remain in the denominator.
6. Never compare BACAG test metrics against numbers copied from another paper's different dataset or protocol.

## 4. Statistical inference
- Paired comparisons use identical query IDs. The primary resampling unit must match the claim: brand for cross-brand generalization, product for product-level claims, and source group for layout/text claims.
- Report raw per-query values, cluster-level means, mean paired improvement, 95% cluster-bootstrap interval, paired cluster sign-flip permutation p-value, effect size, and Holm-adjusted p-values across the predeclared metric family.
- scripts/compare_paired_metrics.py performs paired cluster bootstrap and sign-flip tests from JSONL. It gives equal inferential weight to independent clusters and uses exact sign-flip enumeration for up to 16 clusters.
- The box evaluator reports class-wise presence/IoU metrics with cluster-bootstrap intervals. Use brand bootstrap for unseen-brand claims and product bootstrap for product-level claims when the data support those units.
- Predeclare one primary endpoint and one primary comparator. Secondary endpoints are multiplicity-corrected. Report effect sizes and intervals, not only p-values.
- Three model seeds are a practical minimum for model-training variability, not a guarantee of adequate statistical power. For a two-sided exact sign-flip test, fewer than six nonzero independent clusters cannot attain p < 0.05 (minimum attainable p = 2 / 2^n); ten or more independent clusters are preferable for cluster-bootstrap interval stability. The comparison script reports this resolution limit and warns when cluster counts are small. Determine sample size/power from a pilot variance estimate without using the confirmatory test set.

## 5. Human study minimum
- Recruit raters who did not build the system; blind method identity and randomize presentation order.
- Use paired, same-brief comparisons with identical product, copy, canvas, and allowed references.
- Collect separate judgments for brand fit, exact product match, layout/readability, overall preference, and obvious artifacts.
- Include attention checks and a predeclared exclusion rule; report all exclusions.
- Estimate agreement (e.g. Krippendorff alpha for ordinal ratings where appropriate) and confidence intervals clustered by creative and rater.
- If no human study is completed, restrict claims to automated metrics and describe that limitation.

## 6. Required artifacts for every reported result
- Frozen split/reference manifest and SHA-256 hashes.
- Dataset provenance/rights and annotation version.
- Model checkpoint hash, code commit, training config, random seeds, environment and GPU.
- Raw generated images or rights-cleared references to them; raw per-example predictions and metric outputs.
- Evaluator checkpoint/version, OCR engine/version, preprocessing, and metric script commit.
- Failure log, exclusions, and complete denominator.
- Statistical analysis JSON with bootstrap/permutation seeds and correction family.
- A results table regenerated from machine-readable outputs, never hand-entered estimates.

## 7. Result interpretation and acceptance discipline
A positive result is credible only if it is paired, leakage-safe, replicated across seeds, supported by uncertainty estimates, and consistent with ablations. If the full model wins only on one metric while losing important dimensions, report the trade-off. If results are mixed or null, revise the contribution claim rather than cherry-pick.

**No acceptance percentage, metric gain, p-value, or human preference may be promised before the corresponding study is executed.**


### Mixed-direction metric comparison

The paired comparison script supports metric-specific directions in one report. Metrics such as Recall@K, AP, and exact-match rate are higher-is-better; CER, WER, center error, latency, and violation rate are lower-is-better. Example:

```bash
python scripts/compare_paired_metrics.py \
  --input artifacts/metrics/per_query.jsonl \
  --baseline prompt_only --candidate BACAG \
  --lower-is-better headline_text_cer headline_text_wer \
  --output artifacts/metrics/paired_comparison.json
```

Specify every lower-is-better metric explicitly when mixing directions. The script rejects incomplete paired query/metric rows and mismatched cluster IDs rather than silently dropping them.


### Frozen identity-gallery ranking

`scripts/build_identity_retrieval_predictions.py` creates brand/product retrieval rankings for generated region crops using a frozen DINOv2 evaluator. Its episode JSONL must provide generated brand/product crop paths, independently verified gallery IDs and image paths, and human-verified relevant IDs. It never creates identity labels. Example:

```bash
python scripts/build_identity_retrieval_predictions.py \
  --episodes artifacts/retrieval/episodes.jsonl \
  --image-root /path/to/rights-cleared-data \
  --output artifacts/retrieval/rankings.jsonl \
  --model facebook/dinov2-base --device cuda
python scripts/evaluate_creatives.py \
  --predictions artifacts/retrieval/rankings.jsonl \
  --output-jsonl artifacts/metrics/per_query.jsonl \
  --summary artifacts/metrics/summary.json
```

The gallery must be frozen before test evaluation and include hard negatives. The generated product crop must come from the rendered output, not simply reuse the supplied reference asset; otherwise the test becomes a copy-through check rather than an evaluation of rendered-image identity preservation. DINOv2 retrieval is still a diagnostic and must be complemented by human identity judgments or an independent validated evaluator.


Before identity retrieval, crop product/logo regions from generated outputs using the **predicted** layout boxes:

```bash
python scripts/extract_generated_region_crops.py \
  --predictions artifacts/predictions/generated_layouts.jsonl \
  --image-root /path/to/rights-cleared-data \
  --output-dir /path/to/rights-cleared-data/generated_crops \
  --output-jsonl artifacts/retrieval/generated_crops.jsonl
```

The crop manifest supplies generated `product_crop` and `brand_crop` paths. It also preserves failed generations and missing predicted regions with null crop paths; the retrieval evaluator emits an empty ranking for those cases, producing zero Recall/AP/MRR rather than silently dropping the query. Join these rows with a frozen human-verified product/brand gallery and relevant-ID list to create the retrieval episode JSONL. Oracle-box crops may be reported only as an upper-bound diagnostic and must not replace predicted-layout primary results.

For paired layout inference, the box evaluator can also emit per-image macro and class-wise metrics. Run each method on the same frozen query set, then concatenate the per-query JSONL files before using the paired comparison script:

```bash
python scripts/evaluate_boxes.py --predictions bacag_predictions.jsonl \
  --output artifacts/layout/bacag_summary.json --bootstrap-unit brand \
  --per-query-output artifacts/layout/bacag_per_query.jsonl --method BACAG
python scripts/evaluate_boxes.py --predictions baseline_predictions.jsonl \
  --output artifacts/layout/baseline_summary.json --bootstrap-unit brand \
  --per-query-output artifacts/layout/baseline_per_query.jsonl --method prompt_only
cat artifacts/layout/bacag_per_query.jsonl artifacts/layout/baseline_per_query.jsonl > artifacts/layout/paired.jsonl
python scripts/compare_paired_metrics.py --input artifacts/layout/paired.jsonl \
  --baseline prompt_only --candidate BACAG --output artifacts/layout/paired_stats.json
```

The box evaluator's summary report contains its own cluster-bootstrap intervals. The per-query file enables paired method-difference inference. The independent cluster field must be present and consistent for each image across methods.

### Per-query layout and overflow constraints

`scripts/evaluate_layout_constraints.py` exports paired per-query rates for safe-margin violations, product/text overlap, missing required regions, and text overflow. Input JSONL requires `query_id`, `cluster_id`, `method`, and normalized `regions` boxes; optional `required_regions` and `required_text_fields` define the denominator explicitly. The output can be concatenated across methods and passed to `scripts/compare_paired_metrics.py` with these rate/count metrics marked lower-is-better. Report the per-query denominator and missing-region policy; do not compare only the subset of outputs that happened to render all regions.

