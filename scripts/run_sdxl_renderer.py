#!/usr/bin/env python3
"""One BACAG renderer training run on SDXL (one mode, one seed). Six runs = 2 modes x 3 seeds.

Training uses only the training split (products not held out). Reference images for the identity and brand
targets come from the same training split: identity from other ads of the same product, brand from other
products of the same brand. Each run writes a log, LoRA checkpoints, and a summary.

Status: the model code path was validated on Kaggle for one forward and backward per term (smoke test).
The multi-step loop is not yet validated on GPU.
"""
import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ocr_crnn as oc  # noqa: E402
import renderer_loop as rl  # noqa: E402
import renderer_objectives as ro  # noqa: E402
import sdxl_smoke as sx  # noqa: E402

CANVAS = 1024  # synthetic ads are 1024 px; boxes_px are in this space
PROMPT = "a product advertisement with a logo, a headline and a price"
LAYOUT_CLASSES = ("product", "logo", "headline", "price")


def class_layout(term, boxes, class_pos, mask_fn):
    values = [term(class_pos[c], mask_fn(boxes[c])) for c in LAYOUT_CLASSES if c in boxes and c in class_pos]
    if not values:
        raise ValueError("no layout class present in this sample")
    return sum(values) / len(values)


def build_samples(train_rows):
    by_product, by_brand = defaultdict(list), defaultdict(list)
    for r in train_rows:
        by_product[r["product_id"]].append(r)
        by_brand[r["brand_id"]].append(r)
    samples = []
    for r in train_rows:
        if not r.get("texts"):
            continue
        identity_refs = [x["image_path"] for x in by_product[r["product_id"]] if x["image_path"] != r["image_path"]]
        brand_refs = [x["image_path"] for x in by_brand[r["brand_id"]] if x["product_id"] != r["product_id"]]
        if identity_refs and brand_refs:
            samples.append({"row": r, "identity_refs": identity_refs, "brand_refs": brand_refs})
    return samples


def trainable_predicate(term):
    return lambda name: "lora" in name and f".{term}." in name


class SDXLRenderer:
    def __init__(self, args, device):
        from diffusers import AutoencoderKL, StableDiffusionXLPipeline
        from layout_attention import AttentionStore, install_layout_processors, layout_term
        from peft import LoraConfig
        from transformers import CLIPVisionModelWithProjection

        self.device = device
        self.image_root = Path(args.image_root)
        self.resolution = args.resolution
        vae = AutoencoderKL.from_pretrained(args.vae, torch_dtype=torch.float16)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.float16).to(device)
        for p in self.pipe.vae.parameters():
            p.requires_grad_(False)
        self.unet = self.pipe.unet
        if hasattr(self.unet, "enable_gradient_checkpointing"):
            self.unet.enable_gradient_checkpointing()
        self.unet.train()
        for term in ro.TERMS:
            self.unet.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank,
                                             target_modules=["to_q", "to_k", "to_v", "to_out.0"]), adapter_name=term)
        self.unet.set_adapters(list(ro.TERMS))
        for name, p in self.unet.named_parameters():
            trainable = "lora" in name and any(f".{t}." in name for t in ro.TERMS)
            p.requires_grad_(trainable)
            if trainable:
                p.data = p.data.float()
        self.groups = {t: [p for n, p in self.unet.named_parameters() if p.requires_grad and trainable_predicate(t)(n)]
                       for t in ro.TERMS}

        self.store = AttentionStore()
        install_layout_processors(self.unet, self.store)
        self.layout_term = layout_term

        self.clip = CLIPVisionModelWithProjection.from_pretrained(args.clip_model, torch_dtype=torch.float16).to(device).eval()
        for p in self.clip.parameters():
            p.requires_grad_(False)

        ocr = oc.CRNN(hidden=128)
        ocr.load_state_dict(torch.load(args.ocr_checkpoint, map_location="cpu"))
        self.ocr = oc.freeze(ocr).to(device)

        tokens = self.pipe.tokenizer(PROMPT).input_ids
        self.class_pos = {c: tokens.index(self.pipe.tokenizer.encode(c, add_special_tokens=False)[0])
                          for c in LAYOUT_CLASSES}
        with torch.no_grad():
            self.prompt_embeds, _, self.pooled, _ = self.pipe.encode_prompt(
                PROMPT, device=device, num_images_per_prompt=1, do_classifier_free_guidance=False)
        self.alphas = self.pipe.scheduler.alphas_cumprod.to(device)
        self.time_ids = torch.tensor([[self.resolution, self.resolution, 0, 0, self.resolution, self.resolution]],
                                     device=device, dtype=torch.float16)
        self.feature_cache = {}

    def image_tensor(self, rel_path):
        return sx.load_image(self.image_root / rel_path, self.resolution).to(self.device)

    @torch.no_grad()
    def clip_feature(self, rel_path):
        if rel_path not in self.feature_cache:
            img = self.image_tensor(rel_path).float()
            feat = self.clip(pixel_values=sx.preview_for_encoder(img).half()).image_embeds.float()
            self.feature_cache[rel_path] = feat.detach()
        return self.feature_cache[rel_path]

    def target_feature(self, paths):
        return torch.cat([self.clip_feature(p) for p in paths], dim=0).mean(dim=0, keepdim=True)

    def forward(self, sample, step_seed):
        row = sample["row"]
        gen = torch.Generator(self.device).manual_seed(step_seed)
        image = self.image_tensor(row["image_path"]).float()
        with torch.no_grad():
            latents = self.pipe.vae.encode(image.half()).latent_dist.mean.float() * self.pipe.vae.config.scaling_factor
        t = int(torch.randint(100, 900, (1,), generator=gen, device=self.device).item())
        abar = float(self.alphas[t])
        noise = torch.randn(latents.shape, generator=gen, device=self.device)
        x_t = math.sqrt(abar) * latents + math.sqrt(1.0 - abar) * noise

        self.store.clear()
        eps = self.unet(x_t.half(), t, encoder_hidden_states=self.prompt_embeds.half(),
                        added_cond_kwargs={"text_embeds": self.pooled.half(), "time_ids": self.time_ids}).sample
        x0_hat = sx.x0_from_eps(x_t.float(), eps.float(), abar)
        decoded = self.pipe.vae.decode((x0_hat / self.pipe.vae.config.scaling_factor).half()).sample

        feat = self.clip(pixel_values=sx.preview_for_encoder(decoded).half()).image_embeds.float()
        identity = sx.cosine_term(feat, self.target_feature(sample["identity_refs"]).to(feat.device))
        brand = sx.cosine_term(feat, self.target_feature(sample["brand_refs"]).to(feat.device))

        layout = class_layout(
            lambda pos, mask: self.layout_term(self.store.entries, [pos], mask, grid=4),
            row["boxes_px"], self.class_pos,
            lambda box: sx.box_grid_mask(box, CANVAS, 4).to(self.device))

        text_items = [(row["boxes_px"][c], row["texts"][c]) for c in oc.TEXT_CLASSES if c in row["texts"]]
        img01 = ((decoded.float().clamp(-1, 1) + 1.0) / 2.0).expand(len(text_items), -1, -1, -1)
        crops = oc.crop_differentiable(img01, [b for b, _ in text_items], canvas=CANVAS)
        with torch.backends.cudnn.flags(enabled=False):
            log_probs = self.ocr(crops)
        text = oc.ctc_text_loss(log_probs, [s for _, s in text_items])
        return {"identity": identity, "brand": brand, "layout": layout, "text": text}

    def save(self, path):
        state = {t: {n: p.detach().cpu() for n, p in self.unet.named_parameters() if trainable_predicate(t)(n)}
                 for t in ro.TERMS}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--ocr-checkpoint", type=Path, required=True)
    ap.add_argument("--mode", choices=["joint", "sequential"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--holdout-every", type=int, default=4)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--vae", default="madebyollin/sdxl-vae-fp16-fix")
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--weights", default='{"identity":1,"brand":1,"layout":1,"text":1}')
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device. Run on Kaggle GPU or the cluster.")
    device = torch.device("cuda")
    rows = oc.load_annotations(args.annotations)
    train_rows, _ = oc.split_by_product(rows, args.holdout_every)
    samples = build_samples(train_rows)
    if not samples:
        raise SystemExit("no trainable samples: each product needs another ad and each brand another product")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    renderer = SDXLRenderer(args, device)
    out = args.output_dir / f"{args.mode}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    def on_checkpoint(step, tag):
        renderer.save(out / f"lora_{tag}_step{step}.pt")

    weights = json.loads(args.weights)
    log = rl.train(args.mode, renderer.groups, renderer.forward, samples, args.steps, args.lr, weights,
                   seed=args.seed, on_checkpoint=on_checkpoint, checkpoint_every=args.checkpoint_every)
    (out / "log.json").write_text(json.dumps(log), encoding="utf-8")
    tail = log[-100:]
    summary = {
        "mode": args.mode, "seed": args.seed, "steps_per_stage": args.steps, "lr": args.lr, "rank": args.rank,
        "training_samples": len(samples), "train_products_held_out_excluded": True,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "last_100_mean": {k: sum(r[k] for r in tail) / len(tail) for k in ("identity", "brand", "layout", "text", "total")},
        "note": "training log, not a paper result; evaluation is a separate step",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
