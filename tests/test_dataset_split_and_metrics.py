import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ad_metrics as am  # noqa: E402
import dataset_split as ds  # noqa: E402


def rows(n_brands=40, prods=3, ads=2):
    out = []
    for b in range(n_brands):
        for p in range(prods):
            for a in range(ads):
                out.append({"brand_id": f"B{b}", "product_id": f"B{b}-P{p}", "sample_id": f"B{b}-P{p}-{a}"})
    return out


def test_split_is_deterministic_and_covers_all_rows():
    a = ds.assign(rows())
    b = ds.assign(rows())
    assert a == b
    assert len(a) == len(rows())
    assert {r["split"] for r in a} == {"train", "val", "test_product_disjoint", "test_heldout_brand"}


def test_no_leakage_across_splits():
    assert ds.check_leakage(ds.assign(rows())) == []


def test_leakage_detector_catches_shared_product():
    bad = [{"brand_id": "B1", "product_id": "P", "split": "train"}, {"brand_id": "B1", "product_id": "P", "split": "val"}]
    assert ds.check_leakage(bad)


def test_leakage_detector_catches_heldout_brand_in_train():
    bad = [{"brand_id": "B1", "product_id": "P1", "split": "test_heldout_brand"},
           {"brand_id": "B1", "product_id": "P2", "split": "train"}]
    assert ds.check_leakage(bad)


def test_wer_basic():
    assert am.wer("buy one get one", "buy one get one") == 0.0
    assert am.wer("buy one get one", "buy one get") == 0.25
    assert am.wer("", "") == 0.0


def test_intersection_fraction():
    assert am.intersection_fraction((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert am.intersection_fraction((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_layout_violations_detects_text_over_product_and_out_of_canvas():
    v = am.layout_violations({"product": [100, 100, 400, 400], "headline": [200, 200, 200, 60],
                              "price": [900, 900, 225, 92]}, canvas=1024)
    assert "headline overlaps product" in v
    assert "price outside canvas" in v


def test_clean_layout_has_no_violations():
    assert am.layout_violations({"background": [0, 0, 1024, 1024], "product": [300, 300, 200, 200],
                                 "headline": [20, 20, 400, 100]}, canvas=1024) == []


def test_generator_layout_is_clean_for_one_sample():
    rec = {"background": [0, 0, 1024, 1024], "product": [299, 290, 111, 171], "logo": [79, 839, 85, 63],
           "headline": [98, 77, 762, 107], "body_copy": [95, 289, 130, 143], "price": [734, 287, 225, 92],
           "call_to_action": [655, 845, 307, 82]}
    assert am.layout_violations(rec, canvas=1024) == []
