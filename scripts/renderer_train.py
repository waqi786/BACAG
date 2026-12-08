"""Renderer training loop for the BACAG joint and sequential conditions.

Status: the logic is tested on CPU with small stub modules (`--dry-run`). The SDXL path (`--backend sdxl`)
loads diffusers components and has NOT been run on a GPU in this repository. It must be run once on
Kaggle or HPC before any number from it is used. The output of any run is a training log, not a result.

Each step does the following:
1. Sample a timestep t and noise, and get the noisy latent x_t.
2. The denoiser predicts eps. The clean latent is x0_hat = (x_t - sqrt(1 - abar_t) * eps) / sqrt(abar_t).
3. A frozen decoder maps x0_hat to a 256 px preview (decision D8).
4. The four terms are computed on the preview and on the cross-attention maps (see renderer_objectives.py).
5. Joint mode: one backward pass on the weighted sum, one optimiser step.
   Sequential mode: one stage per term, in the order given by renderer_objectives.sequential_plan.
   Each stage updates only its own LoRA group, and earlier groups stay frozen.

Usage (dry run, CPU):
  python scripts/renderer_train.py --mode joint --backend stub --steps 3 --output /tmp/run/log.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import renderer_objectives as ro  # noqa: E402

LORA_GROUPS = {term: f"lora_{term}" for term in ro.TERMS}


class StubDenoiser(nn.Module):
    """Tiny denoiser with one parameter group per objective, so the stage logic can be tested."""

    def __init__(self, dim=16):
        super().__init__()
        self.lora = nn.ModuleDict({t: nn.Linear(dim, dim, bias=False) for t in ro.TERMS})
        self.base = nn.Linear(dim, dim)

    def forward(self, x_t, t_emb, cond):
        h = self.base(x_t) + t_emb + cond
        for group in self.lora.values():
            h = h + group(h)
        return h


class StubComponents:
    def __init__(self, dim=16, seed=0):
        torch.manual_seed(seed)
        self.dim = dim
        self.denoiser = StubDenoiser(dim)
        self.decoder = nn.Linear(dim, 3 * 4 * 4)
        self.identity_encoder = nn.Linear(3 * 4 * 4, 8)
        self.brand_encoder = nn.Linear(3 * 4 * 4, 8)
        self.ocr = nn.Linear(3 * 4 * 4, 6)
        for frozen in (self.decoder, self.identity_encoder, self.brand_encoder, self.ocr):
            for p in frozen.parameters():
                p.requires_grad_(False)

    def decode_preview(self, x0):
        return self.decoder(x0)

    def terms(self, x0, batch):
        preview = self.decode_preview(x0)
        gen_feat = self.identity_encoder(preview)
        identity = ro.cosine_loss(gen_feat, batch["product_feature"])
        brand = ro.cosine_loss(self.brand_encoder(preview), batch["brand_feature"])
        attn = torch.sigmoid(preview.view(preview.shape[0], 3, 4, 4)).sum(dim=1)
        layout = ro.soft_iou_loss(attn, batch["layout_mask"])
        log_probs = self.ocr(preview).log_softmax(dim=-1).unsqueeze(0).expand(10, -1, -1)
        text = ro.ctc_text_loss(
            log_probs,
            batch["text_targets"],
            torch.full((preview.shape[0],), 10, dtype=torch.long),
            torch.full((preview.shape[0],), batch["text_targets"].shape[0] // preview.shape[0], dtype=torch.long),
        )
        return {"identity": identity, "brand": brand, "layout": layout, "text": text}


def alpha_bar(t, steps=1000):
    betas = torch.linspace(1e-4, 0.02, steps)
    return torch.cumprod(1.0 - betas, dim=0)[t]


def make_batch(components, batch_size, seed):
    g = torch.Generator().manual_seed(seed)
    return {
        "latent": torch.randn(batch_size, components.dim, generator=g),
        "product_feature": torch.randn(batch_size, 8, generator=g),
        "brand_feature": torch.randn(batch_size, 8, generator=g),
        "layout_mask": torch.rand(batch_size, 4, 4, generator=g),
        "text_targets": torch.randint(1, 6, (2 * batch_size,), generator=g),
    }


def forward_terms(components, batch, step_seed):
    g = torch.Generator().manual_seed(step_seed)
    t = torch.randint(0, 1000, (1,), generator=g).item()
    abar = alpha_bar(t)
    noise = torch.randn(batch["latent"].shape, generator=g)
    x_t = math.sqrt(abar) * batch["latent"] + math.sqrt(1 - abar) * noise
    t_emb = torch.full_like(x_t, t / 1000.0)
    eps = components.denoiser(x_t, t_emb, torch.zeros_like(x_t))
    x0_hat = (x_t - math.sqrt(1 - abar) * eps) / math.sqrt(abar)
    return components.terms(x0_hat, batch)


def trainable_groups(components):
    return {term: [p for n, p in components.denoiser.named_parameters() if f"lora.{term}." in n] for term in ro.TERMS}


def run(mode, components, steps, lr, weights, batch_size=2):
    groups = trainable_groups(components)
    all_params = [p for g in groups.values() for p in g]
    before = {term: [p.detach().clone() for p in groups[term]] for term in ro.TERMS}
    log = []
    if mode == "joint":
        optimiser = torch.optim.Adam(all_params, lr=lr)
        for step in range(steps):
            batch = make_batch(components, batch_size, seed=step)
            terms = forward_terms(components, batch, step_seed=step)
            total = ro.joint_objective(terms, weights)
            optimiser.zero_grad()
            total.backward()
            optimiser.step()
            log.append({"step": step, "stage": "joint", **{k: float(v.detach()) for k, v in terms.items()}, "total": float(total.detach())})
    elif mode == "sequential":
        for stage in ro.sequential_plan():
            term = stage["term"]
            optimiser = torch.optim.Adam(groups[term], lr=lr)
            for step in range(steps):
                batch = make_batch(components, batch_size, seed=1000 * stage["stage"] + step)
                terms = forward_terms(components, batch, step_seed=1000 * stage["stage"] + step)
                loss = ro.sequential_objective(terms, weights, stage)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                log.append({"step": step, "stage": term, **{k: float(v.detach()) for k, v in terms.items()}, "loss": float(loss.detach())})
            for p in groups[term]:
                p.requires_grad_(False)
    else:
        raise ValueError("mode must be joint or sequential")
    changed = {
        term: any(not torch.equal(a, b.detach()) for a, b in zip(groups[term], before[term]))
        for term in ro.TERMS
    }
    return {"mode": mode, "steps": steps, "lora_group_changed": changed, "log": log}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["joint", "sequential"], required=True)
    parser.add_argument("--backend", choices=["stub", "sdxl"], default="stub")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weights", type=str, default='{"identity":1,"brand":1,"layout":1,"text":1}')
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.backend == "sdxl":
        raise SystemExit("The SDXL backend is not validated in this repository. Run it on GPU first, then add the loader.")
    weights = json.loads(args.weights)
    components = StubComponents()
    result = run(args.mode, components, args.steps, args.lr, weights)
    result["backend"] = "stub (CPU dry run, not a result)"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
