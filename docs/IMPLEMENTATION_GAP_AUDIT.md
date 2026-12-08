# BACAG Implementation Gap Audit

This document records issues identified in the repository notebook and methodology figure during the initial review. Re-check each item against current code before marking it resolved.

| Area | Observed issue | Required correction / verification |
|---|---|---|
| Data availability | Notebook expects local VintageRed and PinkVector ZIP archives, while the repository previously tracked 43 PinkVector and 50 VintageRed PNG files. These were removed from the current tree (copyrighted third-party ads); the notebook reads owner-supplied ZIPs. | Reconcile notebook archive expectations with tracked image directories; inventory, hash, deduplicate, verify provenance/rights, and add clear missing-data errors. Clean checkout must support a data-free smoke test. |
| Annotation scale | Current annotation JSON contains 28 images across 7 brands. | Treat as pilot data; expand and manually audit before benchmark claims. |
| Annotation quality | Saliency and OCR box heuristics are used as semantic product/headline/CTA labels. | Mark heuristic proposals as noisy labels; create annotation guide and verified evaluation subset. |
| Layout-to-renderer path | Renderer trainer assigns layout embedding from scene embedding; predicted semantic boxes are not demonstrably consumed by the renderer. | Implement and unit-test explicit spatial conditioning; verify that changing boxes changes the spatial condition. |
| Training/inference parity | Generation path uses prompt, depth control, and optional product image, but does not clearly reuse trained brand-fusion and layout-planner outputs. | Define one conditioning API used by training and inference; test parity. |
| Differentiability | Generated tensors are converted to PIL for identity loss. | Remove PIL conversion from differentiable losses; use tensor-compatible feature extraction and test gradient flow. |
| Optimizer coverage | Some modules appear trainable but are not included in the optimizer; frozen/trainable states are not clearly controlled. | Enumerate trainable parameters, assert optimizer coverage, and log gradient norms. |
| Objective implementation | Layout/text loss weights are declared but not clearly used in renderer optimization. | Connect each claimed objective to an actual loss and verify its gradient path; remove unsupported claims otherwise. |
| Data leakage | Random image-level splitting and full-registry brand centroids risk test-brand leakage. | Use group/brand-disjoint splits; fit learned statistics on training data only. |
| Benchmark execution | CreatiDesign subset is loaded, but complete comparable baseline evaluation is not evident. | Implement baseline adapters and run all methods under the same protocol; otherwise mark unavailable. |
| Metrics | Saliency detection presence is treated as layout success. | Replace with region-level IoU/center/size metrics against verified target boxes. |
| Ablations | Some disabled components are represented by zero-valued metrics; some paths may remain active. | Disable the component at model level and recompute all metrics normally. |
| Reproducibility | Notebook has no saved execution outputs; dependencies are incompletely pinned and timm is missing from requirements. | Build a pinned environment, scripts, tests, run logs, and smoke test. |
| Resource handling | SDXL/ControlNet training may exceed typical available GPU memory. | Add device/VRAM checks, configurable smoke tests, mixed precision options, and explicit resource estimates. |

## Resolution policy

A row is resolved only when:
1. Relevant code/configuration has changed.
2. A targeted test or reproducible experiment verifies the behavior.
3. The result is documented with command, environment, and output.

Do not mark an issue resolved based only on a code edit or successful import.
