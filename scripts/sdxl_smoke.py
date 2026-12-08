#!/usr/bin/env python3
"""Session 1 GPU smoke test for the SDXL renderer path.

Purpose: show that each implemented renderer term sends a finite, non-zero gradient to its own
LoRA adapter, and that the other adapters receive nothing from that term.

Scope, stated plainly:
- Implemented terms: identity and brand (cosine losses on CLIP features of a decoded 256 px preview).
- Not implemented here: layout (needs cross-attention maps) and text (needs a frozen OCR recogniser).
  They are reported as not_implemented, and the script exits non-zero until they are added and tested.
- This file has NOT been run on a GPU in this repository. Its first real run is the Kaggle smoke test.
  Any output is a plumbing check, not a result.

Requires CUDA, diffusers 0.30.0, transformers 4.44.0, peft. Stops with a clear message otherwise.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

TERMS = ("identity", "brand", "layout", "text")
IMPLEMENTED = ("identity", "brand", "layout", "text")
OCR_CHECKPOINT = Path(__file__).resolve().parents[1] / "bacag_workspace" / "checkpoints" / "ocr_crnn.pt"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def group_report(named_params, predicates):
    report = {}
    for term, predicate in predicates.items():
        grads = [p.grad for name, p in named_params if predicate(name) and p.grad is not None]
        if not grads:
            report[term] = {"params": 0, "status": "no_grad"}
            continue
        finite = all(bool(torch.isfinite(g).all()) for g in grads)
        norm = float(sum(float(g.float().pow(2).sum()) for g in grads) ** 0.5)
        report[term] = {"params": len(grads), "finite": finite, "grad_norm": norm,
                        "status": "ok" if finite and norm > 0 else "fail"}
    return report


def x0_from_eps(x_t, eps, abar):
    return (x_t - math.sqrt(1.0 - abar) * eps) / math.sqrt(abar)


def cosine_term(features, targets):
    return (1.0 - F.cosine_similarity(features, targets, dim=-1)).mean()


CLIP_INPUT = 224


PREVIEW_SIZE = 256


def preview_for_encoder(decoded, size=CLIP_INPUT):
    img = (decoded.float().clamp(-1, 1) + 1.0) / 2.0
    img = F.interpolate(img, size=(PREVIEW_SIZE, PREVIEW_SIZE), mode="bilinear", align_corners=False)
    img = F.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(CLIP_MEAN, device=img.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=img.device).view(1, 3, 1, 1)
    return (img - mean) / std


def find_annotation(image_path):
    image = Path(image_path).resolve()
    root = image.parents[2]
    rel = image.relative_to(root).as_posix()
    for line in open(root / "annotations.jsonl", encoding="utf-8"):
        row = json.loads(line)
        if row["image_path"] == rel:
            return row
    raise SystemExit(f"no annotation for {rel} in {root}")


def box_grid_mask(box, canvas, grid):
    x, y, w, h = box
    cell = canvas / grid
    mask = torch.zeros(1, 1, grid, grid)
    for i in range(grid):
        for j in range(grid):
            ox = max(0.0, min(x + w, (j + 1) * cell) - max(x, j * cell))
            oy = max(0.0, min(y + h, (i + 1) * cell) - max(y, i * cell))
            mask[0, 0, i, j] = ox * oy / (cell * cell)
    return mask


def predicate_for(term):
    return lambda name: "lora" in name and f".{term}." in name


def load_image(path, size):
    from PIL import Image
    import numpy as np
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    arr = torch.from_numpy(np.array(img)).float().permute(2, 0, 1) / 127.5 - 1.0
    return arr.unsqueeze(0)


def run(args):
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device. Run this on Kaggle GPU or the cluster.")
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    from peft import LoraConfig
    from transformers import CLIPVisionModelWithProjection

    device = torch.device("cuda")
    vae = AutoencoderKL.from_pretrained(args.vae, torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.float16).to(device)
    for p_ in pipe.vae.parameters():
        p_.requires_grad_(False)
    unet = pipe.unet
    checkpointing = False
    if hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
        checkpointing = True
    from layout_attention import AttentionStore, install_layout_processors, layout_term
    from ocr_crnn import CRNN, freeze, crop_differentiable, ctc_text_loss, TEXT_CLASSES
    ocr_path = Path(args.ocr_checkpoint)
    if not ocr_path.exists():
        raise SystemExit(f"OCR checkpoint not found: {ocr_path}. Run scripts/train_ocr_crnn.py first.")
    ocr = CRNN(hidden=128)
    ocr.load_state_dict(torch.load(ocr_path, map_location="cpu"))
    ocr = freeze(ocr).to(device)
    store = AttentionStore()
    processors_installed = install_layout_processors(unet, store)
    lora_cfg = dict(r=args.rank, lora_alpha=args.rank, target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    for term in IMPLEMENTED:
        unet.add_adapter(LoraConfig(**lora_cfg), adapter_name=term)
    unet.set_adapters(list(IMPLEMENTED))
    for name, p in unet.named_parameters():
        trainable = "lora" in name and any(f".{t}." in name for t in IMPLEMENTED)
        p.requires_grad_(trainable)
        if trainable:
            p.data = p.data.float()

    clip = CLIPVisionModelWithProjection.from_pretrained(args.clip_model, torch_dtype=torch.float16).to(device).eval()
    for p in clip.parameters():
        p.requires_grad_(False)

    image = load_image(args.image, args.resolution).to(device)
    with torch.no_grad():
        ref_feat = clip(pixel_values=preview_for_encoder(image.float()).half()).image_embeds.float()
        latents = pipe.vae.encode(image.half()).latent_dist.mean.float() * pipe.vae.config.scaling_factor
        prompt_embeds, _, pooled, _ = pipe.encode_prompt(
            args.prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=False)

    prompt_tokens = pipe.tokenizer(args.prompt).input_ids
    product_token = pipe.tokenizer.encode("product", add_special_tokens=False)[0]
    token_pos = prompt_tokens.index(product_token)
    annotation = find_annotation(args.image)
    target_mask = box_grid_mask(annotation["boxes_px"]["product"], 1024, 4).to(device)
    text_boxes = [annotation["boxes_px"][c] for c in TEXT_CLASSES if c in annotation.get("texts", {})]
    text_strings = [annotation["texts"][c] for c in TEXT_CLASSES if c in annotation.get("texts", {})]
    if not text_strings:
        raise SystemExit("the sample has no text labels; choose another image")

    alphas = pipe.scheduler.alphas_cumprod.to(device)
    t = torch.randint(100, 900, (1,), device=device)
    abar = float(alphas[t])
    noise = torch.randn(latents.shape, device=device, generator=torch.Generator(device).manual_seed(args.seed))
    x_t = math.sqrt(abar) * latents + math.sqrt(1.0 - abar) * noise
    time_ids = torch.tensor([[args.resolution, args.resolution, 0, 0, args.resolution, args.resolution]],
                            device=device, dtype=torch.float16)
    added = {"text_embeds": pooled.to(torch.float16), "time_ids": time_ids}

    named = list(unet.named_parameters())

    def forward_terms():
        store.clear()
        eps = unet(x_t.half(), t, encoder_hidden_states=prompt_embeds.half(), added_cond_kwargs=added).sample
        x0_hat = x0_from_eps(x_t.float(), eps.float(), abar)
        decoded = pipe.vae.decode((x0_hat / pipe.vae.config.scaling_factor).half()).sample
        feat = clip(pixel_values=preview_for_encoder(decoded).half()).image_embeds.float()
        layout = layout_term(store.entries, [token_pos], target_mask, grid=4)
        img01 = ((decoded.float().clamp(-1, 1) + 1.0) / 2.0).expand(len(text_boxes), -1, -1, -1)
        text_crops = crop_differentiable(img01, text_boxes, canvas=1024)
        with torch.backends.cudnn.flags(enabled=False):
            text_log_probs = ocr(text_crops)
        text = ctc_text_loss(text_log_probs, text_strings)
        return {"identity": cosine_term(feat, ref_feat), "brand": cosine_term(feat, ref_feat),
                "layout": layout, "text": text}

    isolated = {}
    for term in IMPLEMENTED:
        unet.set_adapters([term])
        unet.zero_grad(set_to_none=True)
        loss = forward_terms()[term]
        loss.backward()
        isolated[term] = {"loss": float(loss.detach()), "active_adapter": term,
                          "groups": group_report(named, {t_: predicate_for(t_) for t_ in IMPLEMENTED})}
    unet.set_adapters(list(IMPLEMENTED))

    unet.zero_grad(set_to_none=True)
    joint_terms = forward_terms()
    total = sum(joint_terms[t_] for t_ in IMPLEMENTED)
    total.backward()
    del joint_terms, total
    joint = group_report(named, {t_: predicate_for(t_) for t_ in IMPLEMENTED})

    not_implemented = [t_ for t_ in TERMS if t_ not in IMPLEMENTED]
    passed = all(joint[t_]["status"] == "ok" for t_ in IMPLEMENTED)
    import diffusers, transformers, peft
    return {
        "backend": "sdxl (not validated until this script runs on GPU)",
        "versions": {"torch": torch.__version__, "diffusers": diffusers.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__},
        "model": args.model,
        "resolution": args.resolution,
        "rank": args.rank,
        "vae": args.vae,
        "layout_processors_installed": processors_installed,
        "layout_token_position": token_pos,
        "text_strings": text_strings,
        "ocr_checkpoint": str(args.ocr_checkpoint),
        "gradient_checkpointing": checkpointing,
        "gpu": torch.cuda.get_device_name(0),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "joint_groups": joint,
        "isolated_terms": isolated,
        "not_implemented": not_implemented,
        "passed_implemented_terms": passed,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--vae", default="madebyollin/sdxl-vae-fp16-fix")
    ap.add_argument("--ocr-checkpoint", type=Path, default=OCR_CHECKPOINT)
    ap.add_argument("--prompt", default="a product advertisement with a clean background")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed_implemented_terms"] and not result["not_implemented"] else 1


if __name__ == "__main__":
    sys.exit(main())
