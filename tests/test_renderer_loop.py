import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import renderer_loop as rl  # noqa: E402
import renderer_objectives as ro  # noqa: E402


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.w = torch.nn.ParameterDict({t: torch.nn.Parameter(torch.randn(4)) for t in ro.TERMS})

    def forward(self):
        return {t: ((self.w[t] - 1.0) ** 2).sum() for t in ro.TERMS}


def make():
    m = Toy()
    groups = {t: [m.w[t]] for t in ro.TERMS}
    forward = lambda sample, seed: m()
    return m, groups, forward


def snapshot(m):
    return {t: m.w[t].detach().clone() for t in ro.TERMS}


def test_joint_moves_every_group():
    m, groups, forward = make()
    before = snapshot(m)
    log = rl.train("joint", groups, forward, samples=[0], steps=5, lr=0.1, weights={t: 1.0 for t in ro.TERMS})
    assert len(log) == 5
    for t in ro.TERMS:
        assert not torch.equal(before[t], m.w[t].detach())


def test_first_sequential_stage_changes_only_its_own_group():
    m, groups, forward = make()
    start = snapshot(m)
    first_term = ro.sequential_plan()[0]["term"]
    marks = {}
    def cb(step, stage):
        marks.setdefault(stage, snapshot(m))
    rl.train("sequential", groups, forward, samples=[0], steps=3, lr=0.1,
             weights={t: 1.0 for t in ro.TERMS}, on_checkpoint=cb)
    after_first = marks[f"{first_term}_final"]
    assert not torch.equal(start[first_term], after_first[first_term])
    for t in ro.TERMS:
        if t != first_term:
            assert torch.equal(start[t], after_first[t])


def test_sequential_later_stage_does_not_change_earlier_group():
    m, groups, forward = make()
    order = [s["term"] for s in ro.sequential_plan()]
    marks = {}
    def cb(step, stage):
        marks[stage] = snapshot(m)
    rl.train("sequential", groups, forward, samples=[0], steps=4, lr=0.1,
             weights={t: 1.0 for t in ro.TERMS}, on_checkpoint=cb)
    for i, term in enumerate(order[:-1]):
        after_own = marks[f"{term}_final"][term]
        later_snapshot = marks[f"{order[-1]}_final"][term]
        assert torch.equal(after_own, later_snapshot)


def test_rejects_missing_groups_and_empty_samples():
    m, groups, forward = make()
    with pytest.raises(ValueError):
        rl.train("joint", {"identity": groups["identity"]}, forward, [0], 1, 0.1, {t: 1.0 for t in ro.TERMS})
    with pytest.raises(ValueError):
        rl.train("joint", groups, forward, [], 1, 0.1, {t: 1.0 for t in ro.TERMS})
