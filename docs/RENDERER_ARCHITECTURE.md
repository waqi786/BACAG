# Renderer architecture contract

## Shared conditioning path

The renderer now uses one conditioning contract in the notebook:

1. Brand reference images are encoded by the frozen CLIP image backbone plus the trainable brand adapter.
2. Product reference crops are encoded by the product adapter and supplied to IP-Adapter.
3. Ad copy is encoded by the shared text encoder.
4. The layout planner predicts normalized `xywh` boxes. These are projected into the fusion embedding and rasterized into a three-channel spatial control image.
5. The same layout map is passed to SDXL-ControlNet during renderer training and inference.
6. The same learned conditioning-fusion module augments SDXL pooled text embeddings in both paths.

The layout raster uses slot-index colors only. It does not assert that the current pilot slots correspond to product, logo, headline, or CTA classes.

## Data isolation

The renderer dataset is constructed from paths in `TRAIN_INDICES` only. It asserts that every renderer sample belongs to the training path set and excludes unannotated images from this training dataset.

This is still an image-level split. The current annotations do not contain verified product IDs or near-duplicate groups, so product-disjoint and unseen-brand claims remain unsupported. The current renderer training pair also derives the brand embedding and product crop from the same target advertisement; this is a paired reconstruction/self-conditioning setup, not an independently sampled few-shot brand/product-reference protocol. The generation gallery similarly uses each source image as its own reference and is qualitative only.

## Important experimental caveats

- The layout planner is supervised in the preceding layout/brand training stage; renderer gradients do not pass through the discrete PIL rasterizer.
- The ControlNet starts from a depth-conditioned checkpoint but is fine-tuned using layout raster maps. This is a domain shift and must be tested against a ControlNet trained from scratch or a matched layout-control baseline before claiming an advantage.
- The renderer's identity and brand losses use a short differentiable sampling path. They are expensive and require an actual GPU smoke test.
- A clean one-batch run, save/resume test, and inference run are mandatory before any paper result is reported.
- The notebook's dataset demo uses an image as its own brand-style reference for qualitative reconstruction. It is not a few-shot held-out-brand evaluation and must not be used as such.

## Reproduction checks

Run from the repository root:

```bash
python -m unittest tests/test_renderer_contract.py
```

Then run the notebook from a fresh kernel with a single training batch, checkpoint save/resume, and one inference request. Save the exact environment, model revisions, seed, split manifest, and generated artifacts.
