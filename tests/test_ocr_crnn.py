import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ocr_crnn as oc  # noqa: E402


def test_encode_and_greedy_decode_round_trip():
    seq = oc.encode("SALE 20%")
    probs = torch.full((len(seq) + 2, 1, len(oc.CHARSET) + 1), -10.0)
    steps = [0] + seq + [0]
    for t, idx in enumerate(steps):
        probs[t, 0, idx] = 0.0
    assert oc.decode_greedy(probs) == ["SALE 20%"]


def test_model_shapes_and_frozen_after_freeze():
    model = oc.CRNN(hidden=16)
    x = torch.randn(2, 1, oc.CROP_H, oc.CROP_W)
    out = model(x)
    assert tuple(out.shape) == (oc.CROP_W // 4, 2, len(oc.CHARSET) + 1)
    oc.freeze(model)
    assert all(not p.requires_grad for p in model.parameters())


def test_wrong_crop_size_is_refused():
    with pytest.raises(ValueError):
        oc.CRNN(hidden=16)(torch.randn(1, 1, 16, 64))


def test_crop_differentiable_returns_expected_shape_and_gradient():
    img = torch.rand(1, 3, 64, 64, requires_grad=True)
    crop = oc.crop_differentiable(img, [[8, 8, 32, 16]], canvas=64)
    assert tuple(crop.shape) == (1, 1, oc.CROP_H, oc.CROP_W)
    crop.sum().backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()


def test_ctc_loss_is_finite_and_training_reduces_loss_on_a_small_batch():
    torch.manual_seed(0)
    texts = ["SALE", "NEW 2", "BUY NOW"]
    crops = torch.randn(3, 1, oc.CROP_H, oc.CROP_W)
    model = oc.CRNN(hidden=16)
    history = oc.train(model, crops, texts, steps=25, lr=3e-3, batch_size=3)
    assert all(v == v and abs(v) < 1e9 for v in history)
    assert history[-1] < history[0]


def test_character_error_rate_counts_edits():
    assert oc.char_error_rate(["SALE"], ["SALE"]) == 0.0
    assert oc.char_error_rate(["SALX"], ["SALE"]) == pytest.approx(0.25)
    assert oc.char_error_rate([""], ["AB"]) == pytest.approx(1.0)


def test_split_keeps_products_disjoint():
    rows = [{"product_id": f"P{i % 8}"} for i in range(32)]
    train, held = oc.split_by_product(rows, holdout_every=4)
    assert not ({r["product_id"] for r in train} & {r["product_id"] for r in held})
    assert held
