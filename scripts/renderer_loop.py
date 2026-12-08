"""Joint and sequential training loops for the BACAG renderer, independent of the model.

`groups` maps each term to its list of trainable parameters. `forward(sample, step_seed)` returns the four
term losses for one sample. Joint mode optimises the weighted sum in one optimiser. Sequential mode runs one
stage per term (renderer_objectives.sequential_plan), updates only that stage's group, and freezes it
afterwards. Gradients of every parameter are cleared before each backward pass, so stale gradients from an
earlier stage cannot leak into a later one.
"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import renderer_objectives as ro  # noqa: E402


def _record(step, stage, terms, total):
    return {"step": step, "stage": stage, **{k: float(v.detach()) for k, v in terms.items()}, "total": float(total.detach())}


def train(mode, groups, forward, samples, steps, lr, weights, seed=0, on_checkpoint=None, checkpoint_every=0):
    if not samples:
        raise ValueError("no training samples")
    if set(groups) != set(ro.TERMS):
        raise ValueError("groups must contain exactly the four renderer terms")
    rng = random.Random(seed)
    all_params = [p for g in groups.values() for p in g]
    log = []

    if mode == "joint":
        opt = torch.optim.Adam(all_params, lr=lr)
        for step in range(steps):
            sample = samples[rng.randrange(len(samples))]
            terms = forward(sample, seed * 100003 + step)
            total = ro.joint_objective(terms, weights)
            for p in all_params:
                p.grad = None
            total.backward()
            opt.step()
            log.append(_record(step, "joint", terms, total))
            if checkpoint_every and on_checkpoint and (step + 1) % checkpoint_every == 0:
                on_checkpoint(step + 1, "joint")
        if on_checkpoint:
            on_checkpoint(steps, "joint_final")
        return log

    if mode == "sequential":
        for stage in ro.sequential_plan():
            term = stage["term"]
            for p in groups[term]:
                p.requires_grad_(True)
            opt = torch.optim.Adam(groups[term], lr=lr)
            for step in range(steps):
                sample = samples[rng.randrange(len(samples))]
                terms = forward(sample, seed * 100003 + 1000 * stage["stage"] + step)
                loss = ro.sequential_objective(terms, weights, stage)
                for p in all_params:
                    p.grad = None
                loss.backward()
                opt.step()
                log.append(_record(step, term, terms, loss))
                if checkpoint_every and on_checkpoint and (step + 1) % checkpoint_every == 0:
                    on_checkpoint(step + 1, term)
            for p in groups[term]:
                p.requires_grad_(False)
            if on_checkpoint:
                on_checkpoint(steps, f"{term}_final")
        return log

    raise ValueError("mode must be joint or sequential")
