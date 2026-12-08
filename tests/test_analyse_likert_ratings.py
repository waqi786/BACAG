import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_likert_ratings as alr  # noqa: E402


def _synthetic(seed=3, brands=8, prompts=4, raters=3):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(brands):
        for p in range(prompts):
            for r in range(raters):
                for cond, shift in [("BACAG-joint", 1.0), ("BACAG-sequential", 0.0)]:
                    base = 3 + shift + rng.normal(0, 0.4)
                    rating = int(np.clip(round(base), 1, 5))
                    rows.append(
                        {
                            "rater_id": f"r{r}",
                            "brand_id": f"b{b}",
                            "prompt_id": f"p{p}",
                            "condition": cond,
                            "rating": rating,
                        }
                    )
    return pd.DataFrame(rows)


def test_paired_wilcoxon_detects_the_planted_direction():
    df = _synthetic()
    out = alr.paired_wilcoxon(df, "BACAG-joint", "BACAG-sequential")
    assert out["n_pairs"] == 8 * 4
    assert out["median_difference_a_minus_b"] > 0
    assert 0.0 <= out["p_value"] <= 1.0


def test_paired_wilcoxon_requires_both_conditions():
    df = _synthetic()
    with pytest.raises(ValueError):
        alr.paired_wilcoxon(df, "BACAG-joint", "missing")


def test_ordinal_regression_recovers_positive_effect_for_reference_minus_other():
    df = _synthetic()
    out = alr.clustered_ordinal_regression(df, "BACAG-sequential")
    coef = out["coefficients"]["BACAG-joint"]["log_odds_vs_reference"]
    assert coef > 0
    assert out["n_clusters"] == 8
    assert "not a mixed-effects" in out["note"].lower()


def test_load_ratings_rejects_out_of_range(tmp_path):
    df = _synthetic().copy()
    df.loc[0, "rating"] = 7
    path = tmp_path / "ratings.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError):
        alr.load_ratings(path)


def test_cli_writes_report(tmp_path):
    path = tmp_path / "ratings.csv"
    _synthetic().to_csv(path, index=False)
    out = tmp_path / "report.json"
    code = alr.main(
        [
            "--ratings", str(path),
            "--reference", "BACAG-joint",
            "--compare", "BACAG-sequential",
            "--output", str(out),
        ]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report) == {"wilcoxon", "ordinal"}
