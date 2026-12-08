import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import brand_metrics as bm  # noqa: E402


def test_palette_similarity_identical_images_is_one():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[..., 0] = 200
    assert bm.palette_similarity(img, img) == pytest.approx(1.0)


def test_palette_similarity_disjoint_colours_is_zero():
    red = np.zeros((4, 4, 3), dtype=np.uint8)
    red[..., 0] = 255
    blue = np.zeros((4, 4, 3), dtype=np.uint8)
    blue[..., 2] = 255
    assert bm.palette_similarity(red, blue) == pytest.approx(0.0)


def test_palette_rejects_wrong_shape():
    with pytest.raises(ValueError):
        bm.palette_histogram(np.zeros((4, 4), dtype=np.uint8))


def test_cosine_similarity_basic_values():
    assert bm.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert bm.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        bm.cosine_similarity([0, 0], [1, 1])
    with pytest.raises(ValueError):
        bm.cosine_similarity([1, 2], [1, 2, 3])


def test_brand_consistency_is_mean_over_references():
    refs = [[1, 0], [0, 1]]
    assert bm.brand_consistency_score([1, 0], refs) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        bm.brand_consistency_score([1, 0], [])


def test_product_identity_score_matches_cosine():
    assert bm.product_identity_score([1, 1], [1, 1]) == pytest.approx(1.0)


def test_scale_error_zero_for_equal_size_and_symmetric_for_double_or_half():
    assert bm.scale_error([0, 0, 0.2, 0.1], [0.5, 0.5, 0.2, 0.1]) == pytest.approx(0.0)
    assert bm.scale_error([0, 0, 0.4, 0.1], [0, 0, 0.2, 0.1]) == pytest.approx(math.log(2) / 2)
    assert bm.scale_error([0, 0, 0.1, 0.1], [0, 0, 0.2, 0.1]) == pytest.approx(math.log(2) / 2)


def test_scale_error_rejects_degenerate_boxes():
    with pytest.raises(ValueError):
        bm.scale_error([0, 0, 0, 0.1], [0, 0, 0.1, 0.1])


def test_relative_centre_error_zero_for_same_centre_and_scales_with_canvas():
    assert bm.relative_centre_error([0, 0, 0.2, 0.2], [-0.1, -0.1, 0.2, 0.2]) == pytest.approx(0.0)
    shifted = bm.relative_centre_error([0, 0, 0.2, 0.2], [0.2, 0, 0.2, 0.2], 1.0, 1.0)
    assert shifted == pytest.approx(0.2 / math.sqrt(2))


def test_design_hierarchy_consistency_counts_agreeing_pairs():
    areas = {"product": 0.4, "headline": 0.2, "logo": 0.05}
    order = ["product", "headline", "logo"]
    assert bm.design_hierarchy_consistency(areas, order) == pytest.approx(1.0)
    flipped = {"product": 0.05, "headline": 0.2, "logo": 0.4}
    assert bm.design_hierarchy_consistency(flipped, order) == pytest.approx(0.0)
    assert bm.design_hierarchy_consistency({"product": 0.4}, order) is None


def test_text_fidelity_gap_sign():
    assert bm.text_fidelity_gap(0.30, 0.10) == pytest.approx(0.20)
    assert bm.text_fidelity_gap(0.10, 0.30) == pytest.approx(-0.20)


CONFIG = ROOT / "configs" / "bacag_conditions.json"
RESULT_KEYS = {"result", "results", "score", "mean", "p_value", "value", "metric_values"}


def _load():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_conditions_config_has_joint_sequential_and_all_ablations():
    ids = {c["id"] for c in _load()["conditions"]}
    assert {"BACAG-joint", "BACAG-sequential"} <= ids
    for ablation in ["A1", "A2", "A3", "A4", "A6", "A7"]:
        assert any(i.startswith(ablation) for i in ids), ablation


def test_conditions_config_holds_no_result_fields():
    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert key not in RESULT_KEYS, key
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(_load())


def test_joint_and_sequential_share_components():
    conds = {c["id"]: c for c in _load()["conditions"]}
    joint, seq = conds["BACAG-joint"], conds["BACAG-sequential"]
    for key in ["brand_encoder", "layout_planner", "product_identity_loss", "text_fidelity_loss"]:
        assert joint[key] == seq[key]
    assert joint["optimisation"] == "joint"
    assert seq["optimisation"] == "sequential"
