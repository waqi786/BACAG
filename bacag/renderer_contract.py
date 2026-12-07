"""Shared renderer-conditioning contract for BACAG.

Layout slots are deliberately unnamed: current pilot annotations do not verify
product/logo/headline/CTA classes. Boxes use normalized xywh coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class RendererCondition:
    prompt: str
    brand_embedding: torch.Tensor
    product_embedding: torch.Tensor
    text_embedding: torch.Tensor
    layout_boxes: torch.Tensor
    layout_image: Image.Image


def validate_layout_boxes(boxes: torch.Tensor) -> torch.Tensor:
    """Validate [B,K,4] normalized xywh boxes and clamp numerical drift."""
    if not isinstance(boxes, torch.Tensor) or boxes.ndim != 3 or boxes.shape[-1] != 4:
        raise ValueError("layout boxes must be a torch.Tensor with shape [B,K,4]")
    if boxes.shape[1] < 1:
        raise ValueError("at least one layout slot is required")
    if not torch.isfinite(boxes).all():
        raise ValueError("layout boxes contain NaN or infinite values")
    out = boxes.float().clone()
    out[..., 0:2] = out[..., 0:2].clamp(0.0, 1.0)
    out[..., 2:4] = out[..., 2:4].clamp(0.0, 1.0)
    out[..., 2] = torch.minimum(out[..., 2], 1.0 - out[..., 0])
    out[..., 3] = torch.minimum(out[..., 3], 1.0 - out[..., 1])
    return out


def rasterize_layout_boxes(
    boxes: torch.Tensor,
    image_size: int = 512,
    slot_colors: Sequence[tuple[int, int, int]] | None = None,
) -> list[Image.Image]:
    """Render planner slots as a 3-channel spatial control map.

    Colors identify slot indices only; they do not imply semantic classes.
    The operation is intentionally non-differentiable. The planner is trained
    by its supervised layout objective, while the renderer learns to use maps.
    """
    if image_size < 32:
        raise ValueError("image_size must be at least 32")
    boxes = validate_layout_boxes(boxes).detach().cpu()
    colors = list(slot_colors or [
        (255, 255, 255), (180, 180, 180), (100, 100, 100), (220, 220, 220),
        (140, 140, 140), (60, 60, 60), (200, 200, 200), (120, 120, 120),
    ])
    outputs: list[Image.Image] = []
    for sample in boxes:
        canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        for slot, row in enumerate(sample.tolist()):
            x, y, w, h = row
            if w <= 0 or h <= 0:
                continue
            x1 = int(round(x * (image_size - 1)))
            y1 = int(round(y * (image_size - 1)))
            x2 = int(round((x + w) * (image_size - 1)))
            y2 = int(round((y + h) * (image_size - 1)))
            draw.rectangle((x1, y1, x2, y2), fill=colors[slot % len(colors)])
        outputs.append(canvas)
    return outputs


def fuse_renderer_conditioning(
    fusion_module,
    brand_embedding: torch.Tensor,
    product_embedding: torch.Tensor,
    layout_boxes: torch.Tensor,
    text_embedding: torch.Tensor,
    pooled_prompt_embedding: torch.Tensor,
) -> torch.Tensor:
    """Apply the exact learned fusion used by both train and inference paths."""
    boxes = validate_layout_boxes(layout_boxes).to(brand_embedding.device)
    layout_embedding = boxes.mean(dim=1)
    # Keep the planner output in the fusion feature space using a deterministic
    # four-coordinate projection supplied by the caller's fusion module.
    if not hasattr(fusion_module, "layout_box_projection"):
        raise AttributeError("fusion module must define layout_box_projection")
    layout_embedding = fusion_module.layout_box_projection(layout_embedding)
    fused = fusion_module(
        brand_embedding, product_embedding, layout_embedding, text_embedding
    )
    if fused.shape != pooled_prompt_embedding.shape:
        raise ValueError(
            f"fused conditioning shape {tuple(fused.shape)} does not match "
            f"pooled prompt shape {tuple(pooled_prompt_embedding.shape)}"
        )
    return pooled_prompt_embedding + fused.to(pooled_prompt_embedding.dtype)
