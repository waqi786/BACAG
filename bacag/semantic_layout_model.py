"""Semantic-class query layout planner and CLIP feature adapters."""
import torch
from torch import nn
import torch.nn.functional as F



class BrandSetAggregator(nn.Module):
    """Permutation-invariant attention encoder for 1/3/5 brand-style references.

    No positional embeddings are used. A Transformer encoder processes the
    unordered reference set and a learned query attends over the encoded set.
    """
    def __init__(self, embed_dim=512, num_heads=8, num_layers=2):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True,
            dropout=0.0, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pool_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pool = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, reference_sets):
        if not isinstance(reference_sets, (list, tuple)) or not reference_sets:
            raise ValueError("reference_sets must be a non-empty list of [K,D] tensors")
        pooled = []
        for refs in reference_sets:
            if not isinstance(refs, torch.Tensor) or refs.ndim != 2 or refs.shape[0] < 1:
                raise ValueError("each brand reference set must have shape [K,D] with K >= 1")
            if refs.shape[-1] != self.pool_query.shape[-1]:
                raise ValueError("brand reference embedding dimension mismatch")
            encoded = self.encoder(refs.unsqueeze(0))
            query = self.pool_query.expand(1, -1, -1)
            value, _ = self.pool(query, encoded, encoded, need_weights=False)
            pooled.append(self.norm(value[:, 0, :]).squeeze(0))
        return torch.stack(pooled, dim=0)


class FeatureAdapter(nn.Module):
    def __init__(self, input_dim=512, output_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class SemanticLayoutPlanner(nn.Module):
    """Predict valid normalized xywh boxes and class-presence logits.

    The box head parameterizes center and size, then converts to top-left xywh
    while constraining every rectangle to remain inside the normalized canvas.
    This prevents invalid boxes (x + w > 1 or y + h > 1) from being emitted by
    the model rather than relying on evaluator-side clipping.
    """

    def __init__(self, embed_dim=512, num_heads=8, num_layers=4, num_classes=7):
        super().__init__()
        self.token_type_embed = nn.Embedding(4, embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.class_queries = nn.Parameter(torch.randn(num_classes, embed_dim) * 0.02)
        self.box_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 4),
        )
        self.presence_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, brand_ref, product_ref, text, scene_prompt_embed,
                return_presence=False):
        tokens = torch.stack(
            [brand_ref, product_ref, text, scene_prompt_embed], dim=1
        )
        type_ids = torch.arange(4, device=tokens.device).unsqueeze(0).expand(
            tokens.size(0), -1
        )
        tokens = tokens + self.token_type_embed(type_ids)
        queries = self.class_queries.unsqueeze(0).expand(tokens.size(0), -1, -1)
        encoded = self.encoder(torch.cat([tokens, queries], dim=1))
        class_features = encoded[:, 4:, :]

        # Decode center_x, center_y, width, height. Since all four values are
        # in (0, 1), scaling the top-left coordinates by the remaining canvas
        # extent guarantees x + width <= 1 and y + height <= 1.
        center_size = self.box_head(class_features).sigmoid()
        center_x, center_y, width, height = center_size.unbind(-1)
        x = center_x * (1.0 - width)
        y = center_y * (1.0 - height)
        boxes = torch.stack([x, y, width, height], dim=-1)

        if return_presence:
            return boxes, self.presence_head(class_features).squeeze(-1)
        return boxes


def masked_layout_loss(predicted, target, mask):
    mask = mask.bool()
    if not mask.any():
        raise ValueError("batch has no annotated semantic regions")
    px, py, pw, ph = predicted.unbind(-1)
    tx, ty, tw, th = target.unbind(-1)
    ix1, iy1 = torch.maximum(px, tx), torch.maximum(py, ty)
    ix2 = torch.minimum(px + pw, tx + tw)
    iy2 = torch.minimum(py + ph, ty + th)
    inter = (ix2 - ix1).clamp_min(0) * (iy2 - iy1).clamp_min(0)
    union = pw * ph + tw * th - inter
    iou = inter / union.clamp_min(1e-8)
    l1 = F.l1_loss(predicted, target, reduction="none").mean(-1)
    weights = mask.to(predicted.dtype)
    denom = weights.sum().clamp_min(1)
    return (((1 - iou) * weights).sum() + (l1 * weights).sum()) / denom, iou


def masked_presence_loss(logits, targets, mask):
    mask = mask.bool()
    if not mask.any():
        raise ValueError("batch has no reviewed class-presence labels")
    losses = F.binary_cross_entropy_with_logits(
        logits, targets.to(logits.dtype), reduction="none"
    )
    return (losses * mask.to(losses.dtype)).sum() / mask.sum().clamp_min(1)
