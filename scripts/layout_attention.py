"""Cross-attention capture and layout maps for the BACAG layout term.

LayoutAttnProcessor replaces the default cross-attention processor on the UNet's attn2 layers. It computes
the same output as diffusers' default processor, and it also keeps the softmax attention probabilities
(with gradients) so the layout loss can compare them with target boxes.

pool_token_maps turns the stored probabilities into one map per layout class on a fixed grid (4 x 4 by
default, as in renderer_objectives). layout_term then gives the soft IoU loss from renderer_objectives.

Status: CPU-tested against diffusers' own processor. Not yet run on the SDXL UNet on GPU.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import renderer_objectives as ro  # noqa: E402


class AttentionStore:
    def __init__(self):
        self.entries = []

    def clear(self):
        self.entries = []


class LayoutAttnProcessor:
    def __init__(self, store, name):
        self.store = store
        self.name = name

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        is_cross = encoder_hidden_states is not None
        residual = hidden_states
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        b, n, _ = hidden_states.shape
        ctx = encoder_hidden_states if is_cross else hidden_states
        heads = attn.heads

        q = attn.to_q(hidden_states)
        k = attn.to_k(ctx)
        v = attn.to_v(ctx)
        d = q.shape[-1] // heads
        q = q.view(b, -1, heads, d).transpose(1, 2)
        k = k.view(b, -1, heads, d).transpose(1, 2)
        v = v.view(b, -1, heads, d).transpose(1, 2)

        probs = ((q @ k.transpose(-1, -2)) * attn.scale).softmax(dim=-1)
        if is_cross and self.store is not None:
            self.store.entries.append({"name": self.name, "probs": probs.mean(dim=1), "h": None, "w": None})
            if input_ndim == 4:
                self.store.entries[-1]["h"] = h
                self.store.entries[-1]["w"] = w

        out = (probs @ v).transpose(1, 2).reshape(b, n, heads * d)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if input_ndim == 4:
            out = out.transpose(1, 2).view(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


def install_layout_processors(unet, store):
    from diffusers.models.attention import Attention
    installed = 0
    for name, module in unet.named_modules():
        if isinstance(module, Attention) and name.endswith("attn2"):
            module.set_processor(LayoutAttnProcessor(store, name))
            installed += 1
    return installed


def pool_token_maps(entries, token_ids, grid=4):
    if not entries:
        raise ValueError("no cross-attention maps were captured")
    per_entry = []
    for e in entries:
        probs = e["probs"]
        b, n, _ = probs.shape
        if e["h"] is not None:
            maps = probs[..., token_ids].transpose(1, 2).reshape(b, len(token_ids), e["h"], e["w"])
        else:
            side = int(round(n ** 0.5))
            maps = probs[..., token_ids].transpose(1, 2).reshape(b, len(token_ids), side, side)
        per_entry.append(F.adaptive_avg_pool2d(maps, (grid, grid)))
    return torch.stack(per_entry, dim=0).mean(dim=0)


def normalise_maps(maps, eps=1e-6):
    peak = maps.flatten(2).amax(dim=-1)[..., None, None]
    return maps / peak.clamp_min(eps)


def layout_term(store_entries, token_ids, target_masks, grid=4):
    pred = normalise_maps(pool_token_maps(store_entries, token_ids, grid))
    if pred.shape != target_masks.shape:
        raise ValueError(f"layout prediction {tuple(pred.shape)} does not match targets {tuple(target_masks.shape)}")
    return ro.soft_iou_loss(pred, target_masks)
