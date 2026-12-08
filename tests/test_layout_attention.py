import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diffusers.models.attention_processor import Attention, AttnProcessor  # noqa: E402

import layout_attention as la  # noqa: E402


def make_attn(query_dim=16, cross_dim=8, heads=2):
    torch.manual_seed(0)
    return Attention(query_dim=query_dim, cross_attention_dim=cross_dim, heads=heads, dim_head=8, bias=True).eval()


def test_matches_diffusers_default_processor_on_cross_attention():
    attn = make_attn()
    x = torch.randn(2, 5, 16)
    ctx = torch.randn(2, 7, 8)
    attn.set_processor(AttnProcessor())
    with torch.no_grad():
        expected = attn(x, encoder_hidden_states=ctx)
    store = la.AttentionStore()
    attn.set_processor(la.LayoutAttnProcessor(store, "test"))
    with torch.no_grad():
        got = attn(x, encoder_hidden_states=ctx)
    assert torch.allclose(got, expected, atol=1e-5)


def test_matches_diffusers_default_processor_on_self_attention_4d_input():
    attn = make_attn(query_dim=16, cross_dim=16)
    x = torch.randn(2, 16, 4, 4)
    attn.set_processor(AttnProcessor())
    with torch.no_grad():
        expected = attn(x)
    attn.set_processor(la.LayoutAttnProcessor(la.AttentionStore(), "self"))
    with torch.no_grad():
        got = attn(x)
    assert got.shape == x.shape
    assert torch.allclose(got, expected, atol=1e-5)


def test_stores_probabilities_that_sum_to_one_and_keep_gradients():
    attn = make_attn()
    store = la.AttentionStore()
    attn.set_processor(la.LayoutAttnProcessor(store, "x"))
    x = torch.randn(1, 6, 16, requires_grad=True)
    ctx = torch.randn(1, 3, 8)
    attn(x, encoder_hidden_states=ctx)
    entry = store.entries[0]
    assert entry["probs"].shape == (1, 6, 3)
    assert torch.allclose(entry["probs"].sum(-1), torch.ones(1, 6), atol=1e-5)
    entry["probs"].sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_pool_and_layout_term_shapes_and_gradient():
    store = la.AttentionStore()
    probs = torch.rand(2, 64, 5, requires_grad=True)
    store.entries.append({"name": "a", "probs": probs.softmax(-1), "h": 8, "w": 8})
    maps = la.pool_token_maps(store.entries, token_ids=[1, 3], grid=4)
    assert tuple(maps.shape) == (2, 2, 4, 4)
    targets = torch.zeros(2, 2, 4, 4)
    targets[:, 0, :2, :2] = 1.0
    loss = la.layout_term(store.entries, token_ids=[1, 3], target_masks=targets, grid=4)
    assert torch.isfinite(loss)
    loss.backward()
    assert probs.grad is not None and torch.isfinite(probs.grad).all()


def test_layout_term_is_zero_when_prediction_matches_target():
    probs = torch.zeros(1, 16, 2)
    probs[0, :, 0] = 1.0
    entries = [{"name": "a", "probs": probs, "h": 4, "w": 4}]
    targets = torch.ones(1, 1, 4, 4)
    loss = la.layout_term(entries, token_ids=[0], target_masks=targets, grid=4)
    assert float(loss) == pytest.approx(0.0, abs=1e-4)


def test_empty_store_is_an_error():
    with pytest.raises(ValueError):
        la.pool_token_maps([], token_ids=[0])
