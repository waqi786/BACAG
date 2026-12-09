import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_generated as ev  # noqa: E402


def test_perfect_text_scores_zero_error():
    s = ev.score_text("SALE NOW", "SALE NOW")
    assert s["exact"] == 1.0 and s["cer"] == 0.0 and s["wer"] == 0.0


def test_one_wrong_word_counts_in_wer():
    s = ev.score_text("SALE NOE", "SALE NOW")
    assert s["exact"] == 0.0 and s["wer"] == 0.5


def test_failed_generations_stay_in_denominator():
    records = [
        {"split": "test_product_disjoint", "status": "ok", "text": {"headline": {"exact": 1.0, "cer": 0.0, "wer": 0.0}}},
        {"split": "test_product_disjoint", "status": "generation_failed", "text": {}},
    ]
    rep = ev.aggregate(records)["test_product_disjoint"]
    assert rep["samples"] == 2
    assert rep["generation_failed"] == 1
    assert rep["failure_rate"] == 0.5
    assert rep["exact_match"] == 1.0


def test_only_test_splits_are_reported_by_aggregate_input():
    records = [{"split": "train", "status": "ok", "text": {}}]
    assert ev.aggregate(records)["train"]["samples"] == 1
