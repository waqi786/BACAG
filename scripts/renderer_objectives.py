"""Differentiable objectives for the BACAG renderer, and the joint and sequential training plans.

Decision D8 (default, recorded in docs/PROPOSAL_TRACEABILITY.md):
- The renderer is a latent diffusion model. Each training step predicts the clean latent x0 from the
  noisy latent and the denoiser output. A frozen decoder maps x0 to a 256 px preview image. The identity,
  brand and text terms are computed on that preview. Gradients flow back through the decoder and the
  denoiser into the LoRA weights.
- The layout term is computed on cross-attention maps for each layout class token, not on detected boxes,
  because box detection is not differentiable.
- Frozen encoders (product and brand feature extractors, and an OCR recogniser) are never updated.

This module only defines the losses and the plans. The GPU training loop lives in the renderer scripts
and has not been run in this repository yet.
"""

import torch
import torch.nn.functional as F

TERMS = ("identity", "brand", "layout", "text")
STAGE_ORDER_DEFAULT = ("brand", "layout", "identity", "text")


def cosine_loss(features, targets):
    """Mean of 1 - cos(a, b) over the batch. Zero when the features match, two when they are opposite."""
    if features.shape != targets.shape:
        raise ValueError("cosine_loss needs matching shapes")
    return (1.0 - F.cosine_similarity(features, targets, dim=-1)).mean()


def soft_iou_loss(pred_mask, target_mask, eps=1e-6):
    """1 - soft IoU between two non-negative maps of shape (batch, ...). Zero for equal maps, one for disjoint maps."""
    if pred_mask.shape != target_mask.shape:
        raise ValueError("soft_iou_loss needs matching shapes")
    flat_p = pred_mask.flatten(1)
    flat_t = target_mask.flatten(1)
    inter = torch.minimum(flat_p, flat_t).sum(dim=1)
    union = torch.maximum(flat_p, flat_t).sum(dim=1)
    return (1.0 - (inter + eps) / (union + eps)).mean()


def ctc_text_loss(log_probs, targets, input_lengths, target_lengths, blank=0):
    """CTC loss for a frozen OCR recogniser. log_probs has shape (T, N, C), already log-softmaxed."""
    return F.ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=blank,
        reduction="mean",
        zero_infinity=True,
    )


def joint_objective(terms, weights):
    """Weighted sum of all four terms, optimised in one backward pass."""
    missing = [t for t in TERMS if t not in terms or t not in weights]
    if missing:
        raise ValueError(f"joint_objective is missing terms or weights: {missing}")
    total = sum(weights[t] * terms[t] for t in TERMS)
    if not torch.isfinite(total):
        raise FloatingPointError("joint objective is not finite")
    return total


def sequential_plan(order=STAGE_ORDER_DEFAULT):
    """Stage-by-stage plan for the sequential ablation (A5).

    Each stage optimises exactly one term. After a stage finishes, its parameter group is frozen before
    the next stage starts. The same four terms and weights are used as in joint_objective, so the
    only difference is the schedule.
    """
    order = tuple(order)
    if sorted(order) != sorted(TERMS):
        raise ValueError("sequential order must contain each term exactly once")
    return [
        {"stage": i + 1, "term": term, "trainable_group": f"lora_{term}", "freeze_after": True}
        for i, term in enumerate(order)
    ]


def sequential_objective(terms, weights, stage):
    """Loss used by one sequential stage. The stage's term, scaled by its weight."""
    if stage["term"] not in terms or stage["term"] not in weights:
        raise ValueError(f"sequential stage {stage['term']} is missing a term or weight")
    return weights[stage["term"]] * terms[stage["term"]]
