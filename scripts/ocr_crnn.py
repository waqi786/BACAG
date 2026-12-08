"""Small CRNN recogniser for the BACAG text term.

Trained with CTC on text crops from the synthetic set, where the strings are known exactly.
After training it is frozen. The renderer then applies it to a differentiable crop of the decoded
preview, and the CTC loss against the target string is the text term.

Status: CPU-tested (shapes, CTC loss, overfitting a small batch). Not yet trained on the full synthetic set.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARSET = " ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!&%-$+:'"
BLANK = 0
CROP_H, CROP_W = 32, 128
TEXT_CLASSES = ("headline", "body_copy", "price", "call_to_action")


def encode(text):
    return [CHARSET.index(c) + 1 for c in text if c in CHARSET]


def decode_greedy(log_probs):
    best = log_probs.argmax(dim=-1).transpose(0, 1)
    out = []
    for seq in best.tolist():
        chars, prev = [], BLANK
        for idx in seq:
            if idx != prev and idx != BLANK:
                chars.append(CHARSET[idx - 1])
            prev = idx
        out.append("".join(chars))
    return out


class CRNN(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),
        )
        self.rnn = nn.LSTM(128, hidden, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(2 * hidden, len(CHARSET) + 1)

    def forward(self, x):
        if x.shape[-2:] != (CROP_H, CROP_W):
            raise ValueError(f"expected crops of {CROP_H}x{CROP_W}, got {tuple(x.shape[-2:])}")
        feat = self.conv(x).mean(dim=2).transpose(1, 2)
        seq, _ = self.rnn(feat)
        return self.fc(seq).log_softmax(dim=-1).transpose(0, 1)


def ctc_text_loss(log_probs, texts, device=None):
    targets = [torch.tensor(encode(t), dtype=torch.long) for t in texts]
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat = torch.cat(targets) if targets else torch.zeros(0, dtype=torch.long)
    input_lengths = torch.full((log_probs.shape[1],), log_probs.shape[0], dtype=torch.long)
    return F.ctc_loss(log_probs, flat, input_lengths, target_lengths, blank=BLANK, reduction="mean", zero_infinity=True)


def crop_differentiable(images, boxes_px, canvas, out_h=CROP_H, out_w=CROP_W):
    """Crop each image (B,C,S,S) at its box (x,y,w,h in canvas pixels), with grid_sample so gradients flow."""
    b = images.shape[0]
    theta = torch.zeros(b, 2, 3, dtype=images.dtype, device=images.device)
    for i, (x, y, w, h) in enumerate(boxes_px):
        theta[i, 0, 0] = w / canvas
        theta[i, 1, 1] = h / canvas
        theta[i, 0, 2] = (x + w / 2) / canvas * 2 - 1
        theta[i, 1, 2] = (y + h / 2) / canvas * 2 - 1
    grid = F.affine_grid(theta, (b, images.shape[1], out_h, out_w), align_corners=False)
    crops = F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)
    gray = crops.mean(dim=1, keepdim=True)
    return (gray - 0.5) / 0.5


def build_crops(annotation_rows, image_root, canvas=1024):
    from PIL import Image
    import numpy as np
    crops, texts = [], []
    root = Path(image_root)
    for row in annotation_rows:
        img = Image.open(root / row["image_path"]).convert("RGB")
        arr = torch.from_numpy(np.array(img)).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        for cls in TEXT_CLASSES:
            if cls not in row.get("texts", {}):
                continue
            box = [row["boxes_px"][cls]]
            crop = crop_differentiable(arr, box, canvas)
            crops.append(crop)
            texts.append(row["texts"][cls])
    return torch.cat(crops, dim=0), texts


def load_annotations(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def train(model, crops, texts, steps, lr=1e-3, batch_size=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    model.train()
    for _ in range(steps):
        idx = torch.randperm(len(texts), generator=g)[:batch_size].tolist()
        log_probs = model(crops[idx])
        loss = ctc_text_loss(log_probs, [texts[i] for i in idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return history


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def char_error_rate(preds, refs):
    total_edits, total_chars = 0, 0
    for p, t in zip(preds, refs):
        d = list(range(len(t) + 1))
        for i in range(1, len(p) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(t) + 1):
                cur = min(d[j] + 1, d[j - 1] + 1, prev + (p[i - 1] != t[j - 1]))
                prev, d[j] = d[j], cur
        total_edits += d[len(t)] if p else len(t)
        total_chars += len(t)
    return total_edits / max(total_chars, 1)


def split_by_product(rows, holdout_every=4):
    products = sorted({r["product_id"] for r in rows})
    held = set(products[::holdout_every])
    return [r for r in rows if r["product_id"] not in held], [r for r in rows if r["product_id"] in held]
