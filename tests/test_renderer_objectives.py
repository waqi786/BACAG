import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import renderer_objectives as ro  # noqa: E402


def test_cosine_loss_zero_for_identical_and_two_for_opposite():
    a = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    assert float(ro.cosine_loss(a, a)) == pytest.approx(0.0, abs=1e-6)
    assert float(ro.cosine_loss(a, -a)) == pytest.approx(2.0, abs=1e-6)


def test_cosine_loss_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        ro.cosine_loss(torch.zeros(2, 3), torch.zeros(2, 4))


def test_soft_iou_loss_zero_for_equal_and_near_one_for_disjoint():
    m = torch.zeros(1, 8, 8)
    m[0, :4, :4] = 1.0
    assert float(ro.soft_iou_loss(m, m)) == pytest.approx(0.0, abs=1e-5)
    disjoint = torch.zeros(1, 8, 8)
    disjoint[0, 4:, 4:] = 1.0
    assert float(ro.soft_iou_loss(m, disjoint)) == pytest.approx(1.0, abs=1e-5)


def test_soft_iou_gradient_reaches_prediction():
    pred = torch.full((1, 4, 4), 0.5, requires_grad=True)
    target = torch.zeros(1, 4, 4)
    target[0, :2] = 1.0
    loss = ro.soft_iou_loss(pred, target)
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_ctc_loss_is_finite_and_differentiable():
    torch.manual_seed(0)
    logits = torch.randn(10, 2, 6, requires_grad=True)
    log_probs = logits.log_softmax(dim=-1)
    targets = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    loss = ro.ctc_text_loss(
        log_probs,
        targets,
        input_lengths=torch.tensor([10, 10]),
        target_lengths=torch.tensor([3, 2]),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def _terms(requires_grad=True):
    torch.manual_seed(1)
    names = ro.TERMS
    return {
        name: torch.tensor(float(i + 1), requires_grad=requires_grad)
        for i, name in enumerate(names)
    }


def test_joint_objective_is_the_weighted_sum():
    terms = _terms()
    weights = {"identity": 1.0, "brand": 0.5, "layout": 2.0, "text": 0.25}
    total = ro.joint_objective(terms, weights)
    expected = sum(weights[t] * terms[t].item() for t in ro.TERMS)
    assert float(total) == pytest.approx(expected)


def test_joint_gradient_reaches_every_term():
    terms = _terms()
    weights = {t: 1.0 for t in ro.TERMS}
    ro.joint_objective(terms, weights).backward()
    for t in ro.TERMS:
        assert terms[t].grad is not None and float(terms[t].grad) == pytest.approx(1.0)


def test_joint_objective_rejects_missing_weight():
    with pytest.raises(ValueError):
        ro.joint_objective(_terms(), {"identity": 1.0})


def test_joint_objective_rejects_non_finite_total():
    terms = _terms()
    terms["brand"] = torch.tensor(float("nan"))
    with pytest.raises(FloatingPointError):
        ro.joint_objective(terms, {t: 1.0 for t in ro.TERMS})


def test_sequential_plan_covers_every_term_once():
    plan = ro.sequential_plan()
    assert [s["term"] for s in plan] == list(ro.STAGE_ORDER_DEFAULT)
    assert sorted(s["term"] for s in plan) == sorted(ro.TERMS)
    assert all(s["freeze_after"] for s in plan)


def test_sequential_plan_rejects_bad_order():
    with pytest.raises(ValueError):
        ro.sequential_plan(("brand", "layout", "identity"))
    with pytest.raises(ValueError):
        ro.sequential_plan(("brand", "brand", "layout", "text"))


def test_sequential_stages_use_the_same_terms_and_weights_as_joint():
    terms = _terms()
    weights = {"identity": 1.0, "brand": 0.5, "layout": 2.0, "text": 0.25}
    staged = sum(
        float(ro.sequential_objective(terms, weights, stage)) for stage in ro.sequential_plan()
    )
    joint = float(ro.joint_objective(terms, weights))
    assert staged == pytest.approx(joint)
