"""Check whether metrics differ significantly between two evaluation runs.

Takes two per-case metric CSVs (e.g. ``metrics.csv`` and ``metrics_crop.csv``)
with columns:
    reference, prediction, label, <metric_1>, <metric_2>, ...

Cases are paired across the two files by ``reference`` (the ground-truth file,
i.e. the subject) and ``label``. For each label independently and each metric,
a paired test is run on the per-subject values:
    - Wilcoxon signed-rank test (default, non-parametric)
    - paired t-test (reported alongside)

Pairs where either value is NaN (e.g. HausdorffDistance95 on an empty
prediction) are dropped for that metric only.

Example:
    python check_significance.py \
        -a metrics.csv -b metrics_crop.csv \
        --name-a full --name-b crop -o significance.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

KEYS = ["reference", "label"]
NON_METRIC = {"reference", "prediction", "label", "EmptyRef", "EmptyPred"}


def get_parser():
    parser = argparse.ArgumentParser(
        description="Paired significance test between two metric CSVs, per label."
    )
    parser.add_argument("-a", required=True, type=Path, help="First metrics CSV.")
    parser.add_argument("-b", required=True, type=Path, help="Second metrics CSV.")
    parser.add_argument("--name-a", default="A", help="Display name for -a.")
    parser.add_argument("--name-b", default="B", help="Display name for -b.")
    parser.add_argument(
        "--metrics", nargs="+", default=None,
        help="Metrics to test (default: every numeric column shared by both files).",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Optional output CSV.")
    return parser


def load(path):
    df = pd.read_csv(path)
    # Normalise the reference so pairing doesn't depend on the folder prefix.
    df["reference"] = df["reference"].map(lambda p: Path(p).name)
    return df


def paired_tests(a, b):
    diff = b - a
    res = {
        "n": len(a),
        "mean_a": a.mean(), "mean_b": b.mean(),
        "median_a": np.median(a), "median_b": np.median(b),
        "mean_diff": diff.mean(), "median_diff": np.median(diff),
        "wilcoxon_p": np.nan, "ttest_p": np.nan,
    }
    if len(a) < 2:
        return res
    if np.any(diff != 0):
        res["wilcoxon_p"] = stats.wilcoxon(a, b).pvalue
        res["ttest_p"] = stats.ttest_rel(a, b).pvalue
    else:
        res["wilcoxon_p"] = res["ttest_p"] = 1.0
    return res


def main():
    args = get_parser().parse_args()
    df_a, df_b = load(args.a), load(args.b)

    if args.metrics is None:
        num_a = {c for c in df_a.select_dtypes("number").columns if c not in NON_METRIC}
        num_b = {c for c in df_b.select_dtypes("number").columns if c not in NON_METRIC}
        metrics = [c for c in df_a.columns if c in num_a & num_b]
    else:
        metrics = args.metrics

    merged = df_a[KEYS + metrics].merge(
        df_b[KEYS + metrics], on=KEYS, suffixes=("_a", "_b"), validate="one_to_one"
    )
    n_unpaired_a = len(df_a) - len(merged)
    n_unpaired_b = len(df_b) - len(merged)
    if n_unpaired_a or n_unpaired_b:
        print(f"Warning: {n_unpaired_a} rows of {args.name_a} and {n_unpaired_b} rows "
              f"of {args.name_b} have no match and are ignored.")

    rows = []
    for label, group in merged.groupby("label"):
        for metric in metrics:
            pair = group[[f"{metric}_a", f"{metric}_b"]].dropna()
            res = paired_tests(pair[f"{metric}_a"].to_numpy(), pair[f"{metric}_b"].to_numpy())
            rows.append({"label": label, "metric": metric, **res})

    out = pd.DataFrame(rows)
    out["significant"] = out["wilcoxon_p"] < args.alpha
    out = out.rename(columns=lambda c: c.replace("_a", f"_{args.name_a}")
                                        .replace("_b", f"_{args.name_b}")
                     if c.endswith(("_a", "_b")) else c)

    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.float_format", "{:.4g}".format):
        for label, group in out.groupby("label"):
            print(f"\n=== Label {label} ({args.name_b} - {args.name_a}) ===")
            print(group.drop(columns="label").to_string(index=False))

    if args.output is not None:
        out.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
