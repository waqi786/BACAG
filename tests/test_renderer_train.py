import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import renderer_objectives as ro  # noqa: E402
import renderer_train as rt  # noqa: E402

WEIGHTS = {"identity": 1.0, "brand": 1.0, "layout": 1.0, "text": 1.0}


def test_joint_dry_run_updates_every_lora_group_and_stays_finite():
    comps = rt.StubComponents(seed=0)
    result = rt.run("joint", comps, steps=3, lr=1e-2, weights=WEIGHTS)
    assert all(result["lora_group_changed"][t] for t in ro.TERMS)
    assert len(result["log"]) == 3
    for row in result["log"]:
        assert all(torch.isfinite(torch.tensor(row[k])) for k in ro.TERMS + ("total",))


def test_sequential_dry_run_follows_the_plan_and_freezes_each_stage():
    comps = rt.StubComponents(seed=0)
    result = rt.run("sequential", comps, steps=2, lr=1e-2, weights=WEIGHTS)
    stages = [row["stage"] for row in result["log"]]
    expected = [s["term"] for s in ro.sequential_plan() for _ in range(2)]
    assert stages == expected
    assert all(result["lora_group_changed"][t] for t in ro.TERMS)
    groups = rt.trainable_groups(comps)
    for term in ro.TERMS:
        assert all(not p.requires_grad for p in groups[term])


def test_sequential_later_stage_does_not_change_earlier_group():
    comps = rt.StubComponents(seed=0)
    groups = rt.trainable_groups(comps)
    first_term = ro.sequential_plan()[0]["term"]
    snapshot = [p.detach().clone() for p in groups[first_term]]
    rest_terms = [s["term"] for s in ro.sequential_plan()[1:]]
    weights = dict(WEIGHTS)
    stage_plan = ro.sequential_plan()

    # Run only the remaining stages after freezing the first group.
    for p in groups[first_term]:
        p.requires_grad_(False)
    for stage in stage_plan[1:]:
        term = stage["term"]
        opt = torch.optim.Adam(groups[term], lr=1e-2)
        batch = rt.make_batch(comps, 2, seed=7)
        terms = rt.forward_terms(comps, batch, step_seed=7)
        loss = ro.sequential_objective(terms, weights, stage)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for before, p in zip(snapshot, groups[first_term]):
        assert torch.equal(before, p.detach())
    assert rest_terms


def test_sdxl_backend_is_refused_until_validated(tmp_path):
    with pytest.raises(SystemExit):
        rt.main(["--mode", "joint", "--backend", "sdxl", "--output", str(tmp_path / "x.json")])


def test_cli_dry_run_writes_log_marked_as_not_a_result(tmp_path):
    out = tmp_path / "joint.json"
    assert rt.main(["--mode", "joint", "--steps", "2", "--output", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert "not a result" in data["backend"]
    assert data["mode"] == "joint"
