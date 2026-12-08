"""Statistics for the BACAG human study (5-point Likert ratings).

Two analyses are produced:
1. Paired Wilcoxon signed-rank test between two conditions. Ratings are averaged per (brand, prompt)
   pair for each rater group first, so each pair contributes one value.
2. Ordinal logit regression of the rating on condition, with standard errors clustered by brand.

Important: statsmodels' OrderedModel has no random effects. The second analysis is therefore a
cluster-robust ordinal regression, not a mixed-effects model. A true ordinal mixed-effects model needs
an external tool (for example R's ordinal::clmm or brms). The report says so explicitly.

Input CSV columns: rater_id, brand_id, prompt_id, condition, rating (integer 1 to 5).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REQUIRED = ["rater_id", "brand_id", "prompt_id", "condition", "rating"]


def load_ratings(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"ratings file is missing columns: {missing}")
    bad = df[~df["rating"].between(1, 5) | df["rating"].isna()]
    if len(bad):
        raise ValueError(f"{len(bad)} rows have a rating outside 1..5 or missing")
    return df


def paired_wilcoxon(df, condition_a, condition_b):
    pivot = (
        df[df["condition"].isin([condition_a, condition_b])]
        .groupby(["brand_id", "prompt_id", "condition"])["rating"]
        .mean()
        .unstack("condition")
        .dropna()
    )
    if condition_a not in pivot.columns or condition_b not in pivot.columns:
        raise ValueError("both conditions must be present")
    if len(pivot) < 2:
        raise ValueError("need at least two complete (brand, prompt) pairs")
    diffs = pivot[condition_a] - pivot[condition_b]
    if np.allclose(diffs, 0):
        statistic, p_value = 0.0, 1.0
    else:
        result = stats.wilcoxon(pivot[condition_a], pivot[condition_b], zero_method="wilcox")
        statistic, p_value = float(result.statistic), float(result.pvalue)
    return {
        "test": "wilcoxon_signed_rank",
        "condition_a": condition_a,
        "condition_b": condition_b,
        "n_pairs": int(len(pivot)),
        "median_difference_a_minus_b": float(np.median(diffs)),
        "statistic": statistic,
        "p_value": p_value,
    }


def clustered_ordinal_regression(df, reference_condition):
    import statsmodels.api as sm
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    conditions = sorted(df["condition"].unique())
    if reference_condition not in conditions:
        raise ValueError("reference condition not found in the data")
    others = [c for c in conditions if c != reference_condition]
    if not others:
        raise ValueError("need at least two conditions")
    exog = pd.get_dummies(df["condition"], drop_first=False).astype(float)
    exog = exog[others]
    exog = sm.add_constant(exog, has_constant="add")
    endog = df["rating"].astype(int)
    groups = pd.factorize(df["brand_id"])[0]
    model = OrderedModel(endog, exog.drop(columns=["const"]), distr="logit")
    fit = model.fit(method="bfgs", disp=False, cov_type="cluster", cov_kwds={"groups": groups})
    names = list(exog.drop(columns=["const"]).columns)
    coefficients = {}
    for name in names:
        coefficients[name] = {
            "log_odds_vs_reference": float(fit.params[name]),
            "std_error_clustered_by_brand": float(fit.bse[name]),
            "p_value": float(fit.pvalues[name]),
        }
    return {
        "test": "ordinal_logit_cluster_robust_by_brand",
        "note": "Not a mixed-effects model. OrderedModel has no random effects.",
        "reference_condition": reference_condition,
        "n_ratings": int(len(df)),
        "n_clusters": int(len(np.unique(groups))),
        "coefficients": coefficients,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ratings", required=True, type=Path)
    parser.add_argument("--reference", required=True, help="reference condition, for example BACAG-joint")
    parser.add_argument("--compare", required=True, help="condition to compare with the reference in the Wilcoxon test")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    df = load_ratings(args.ratings)
    report = {
        "wilcoxon": paired_wilcoxon(df, args.reference, args.compare),
        "ordinal": clustered_ordinal_regression(df, args.reference),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
