# N1 final wording (brand conditioning)

**Status.** Drafted from full-text reading of BrandFusion (WACV 2026). Not yet reviewed by a co-author. Use it as the basis for the related work and the contribution statement, after the points in "Still to decide" are settled.

## What BrandFusion does (from its full paper)

- BrandVLM is LLaVA-1.5-13B, fine-tuned. Its inputs are marketer text only: brand name, sector, post text, date, image description and engagement. It uses no reference images at training or inference.
- It predicts a verbalised style over a 15-attribute taxonomy and a CLIP global embedding. Its loss is MSE on the CLIP embedding plus a verbalisation term with weight 0.1.
- BrandDiffusion-style generation (BrandDM) is PixArt-Sigma or SDXL, conditioned on those predicted representations. Training uses ground-truth representations for 70% of the data and predicted ones for 30%.
- Data: about 246K images from 183 brands, scraped from brand social accounts, labelled by LLaVA-v1.6-34B (not by humans). Evaluation covers 50 seen brands and 26 unseen brands.
- For unseen brands it uses sector-level visual patterns.
- Baselines include SDXL with per-brand DreamBooth LoRA (50 models), SDXL-IPAdapter and Dreamstyler.
- Limitations the authors state: FID does not capture marketing style, long prompts reduce adherence, the user study has 25 participants, and images are 512 px.

## Where BACAG differs (candidate wording)

BACAG conditions the renderer on 1 to 5 visual brand reference images, and keeps the brand channel separate from a same-product crop channel. It does not use marketer text to infer brand style. Brand identity is therefore measured from the same visual evidence the renderer sees, not from a language description of it.

Candidate contribution sentence:

> BACAG learns a brand embedding directly from one to five reference designs, without marketer text and without per-brand fine-tuning, and keeps this brand signal separate from the product-identity signal.

## Claims to avoid

- "First to decouple brand style from generation." BrandFusion already does this, with a different input.
- "No per-brand fine-tuning" as a unique advantage. BrandFusion also avoids it.
- "Generalises to unseen brands." BrandFusion claims this too, through sector priors. BACAG must show it with its own held-out brand split, and compare with a sector-prior condition.

## Still to decide

1. Whether to include BrandFusion as a baseline. Its code and checkpoints must be checked. If they are not public, state that and use a text-context condition built from the same marketer fields as a proxy.
2. Whether the brand encoder should use CLIP or a learned adapter. BrandFusion uses CLIP embeddings as the target, so CLIP is a natural comparison point.
3. The unseen-brand claim needs a sector-matched control, because BrandFusion's generalisation comes from sector patterns.

## Evidence still missing

- Full text of "From Pixels to Context" (ICCV Workshops 2025). Only the abstract was readable. Its DCD-Pipeline and DBA-Attention claims cannot be placed in the related work until the full text is read.
