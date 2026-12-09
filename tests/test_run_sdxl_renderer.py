import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_sdxl_renderer as rr  # noqa: E402


def row(sample_id, product, brand, texts=True):
    r = {"sample_id": sample_id, "image_path": f"images/{sample_id}.png", "product_id": product, "brand_id": brand,
         "boxes_px": {"product": [0, 0, 10, 10]}}
    if texts:
        r["texts"] = {"headline": "SALE"}
    return r


def test_samples_need_identity_and_brand_references_from_other_images():
    rows = [row("a", "P1", "B1"), row("b", "P1", "B1"), row("c", "P2", "B1"), row("d", "P3", "B2")]
    samples = rr.build_samples(rows)
    ids = {s["row"]["sample_id"] for s in samples}
    assert ids == {"a", "b"}
    s_a = next(s for s in samples if s["row"]["sample_id"] == "a")
    assert s_a["identity_refs"] == ["images/b.png"]
    assert set(s_a["brand_refs"]) == {"images/c.png"}


def test_samples_skip_rows_without_text_labels():
    rows = [row("a", "P1", "B1", texts=False), row("b", "P1", "B1")]
    samples = rr.build_samples(rows)
    assert [s["row"]["sample_id"] for s in samples] == []


def test_no_reference_leaks_held_out_rows():
    rows = [row(f"x{i}", f"P{i % 4}", "B1") for i in range(12)]
    from ocr_crnn import split_by_product
    train, held = split_by_product(rows, 4)
    samples = rr.build_samples(train)
    held_paths = {r["image_path"] for r in held}
    for s in samples:
        assert not (set(s["identity_refs"]) | set(s["brand_refs"])) & held_paths


def test_trainable_predicate_matches_only_its_adapter():
    pred = rr.trainable_predicate("identity")
    assert pred("down_blocks.0.attn2.to_q.lora_A.identity.weight")
    assert not pred("down_blocks.0.attn2.to_q.lora_A.brand.weight")
    assert not pred("down_blocks.0.attn2.to_q.weight")


def test_class_layout_averages_present_classes_only():
    boxes = {"product": [0, 0, 1, 1], "logo": [0, 0, 1, 1], "background": [0, 0, 9, 9]}
    class_pos = {"product": 2, "logo": 5, "headline": 7, "price": 9}
    seen = []

    def term(pos, mask):
        seen.append(pos)
        return float(pos)

    value = rr.class_layout(term, boxes, class_pos, lambda box: box)
    assert sorted(seen) == [2, 5]
    assert value == (2 + 5) / 2


def test_class_layout_needs_a_present_class():
    try:
        rr.class_layout(lambda p, m: 0.0, {"background": [0, 0, 1, 1]}, {"product": 1}, lambda b: b)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
