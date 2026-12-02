"""Replay feature selection on training folds and compare AP with locked_24."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from preprocess import require
from study_retained import (
    ALLOW_HISTORICAL, LOCKED, MIN_GAIN, MODELS, NEW, NEW_ARMS, RECORD,
    pair, plan_combinations, qualified, summarize,
)


def read_fold_pairs(directory):
    records = pd.read_csv(directory / "cv_folds.csv", usecols=RECORD,
                          float_precision="round_trip")
    records = records.loc[records.subgroup.isin(["all", "missense"])]
    keys = ["model", "config", "scheme", "subgroup"]
    require(set(records.model) == set(MODELS) and set(records.scheme) == {"variant", "gene"},
            "Unexpected models or split schemes in training scores.")
    require(not records.duplicated([*keys, "fold"]).any() and
            records.groupby(keys).fold.agg(set).map(lambda folds: folds == set(range(1, 6))).all(),
            "Each measured comparison needs five distinct validation folds.")
    require(records.ap.between(0, 1).all(), "Missing or invalid validation AP.")

    assignments = pd.read_csv(directory / "fold_assignments.csv", index_col="source_row")
    require(assignments.index.is_unique and assignments.CLASS.isin([0, 1]).all(),
            "Invalid row IDs or labels in training fold assignments.")
    for scheme in ("variant", "gene"):
        subset = records.query("scheme == @scheme and subgroup == 'all'")
        counts = assignments.groupby(f"{scheme}_fold").CLASS.agg(n="size", positive="sum")
        require(set(counts.index) == set(range(1, 6)) and counts.n.sum() == len(assignments),
                "Incomplete training fold assignments.")
        require(subset.n.eq(subset.fold.map(counts.n)).all() and
                subset.positive.eq(subset.fold.map(counts.positive)).all(),
                "Fold sizes or class counts disagree with the saved train split.")
    # Rebuild delta from the two AP measurements on the same validation rows.
    return pair(records)


def compare_with_baseline(paired):
    primary = paired.query("scheme == 'variant' and subgroup == 'all' and config != @LOCKED")
    rows = []
    for (model, config), group in primary.groupby(["model", "config"]):
        gains = group.delta_ap.to_numpy()
        k = len(gains)
        mean = gains.mean()
        # Nadeau-Bengio correction accounts approximately for overlapping train folds.
        ratio = (group.n / (group.n.sum() - group.n)).mean()
        se = gains.std(ddof=1) * np.sqrt(1 / k + ratio)
        margin = t.ppf(0.975, k - 1) * se
        require(se > 0 or mean == 0, "A constant nonzero gain cannot estimate fold variance.")
        p = 2 * t.sf(abs(mean) / se, k - 1) if se > 0 else 1.0
        rows.append((model, config, mean, int((gains > 0).sum()), mean - margin, mean + margin, p))
    tests = pd.DataFrame(rows, columns=["model", "config", "delta_ap", "folds_up",
                                        "ci_low", "ci_high", "p_value"])
    # Holm step-down adjustment over all nonbaseline models/configurations.
    ordered = tests.p_value.sort_values()
    products = ordered * np.arange(len(ordered), 0, -1)
    tests["p_holm"] = products.cummax().clip(upper=1.0)
    return tests


def analyze_thresholds(directory=NEW):
    """Return the ten selection replays and paired statistics on variant/all."""
    directory = Path(directory)
    paired = read_fold_pairs(directory)
    summary = summarize(paired)
    first_stage = {LOCKED, *ALLOW_HISTORICAL, *NEW_ARMS}
    singles = summary.loc[summary.config.isin(first_stage)]
    expected = json.loads((directory / "selected.json").read_text(encoding="utf-8"))
    rows = []
    for step in range(1, 11):
        threshold = step / 1000
        combinations = plan_combinations(singles, min_gain=threshold)
        candidates = first_stage.union(combinations)
        for model in MODELS:
            measured = summary.query("model == @model and scheme == 'variant' and subgroup == 'all'")
            missing = candidates.difference(measured.config)
            require(not missing, f"Missing training scores for {model} at {threshold}: {sorted(missing)}")
            eligible = qualified(summary.loc[summary.config.isin(candidates)], model, min_gain=threshold)
            selected = eligible[0] if eligible else LOCKED
            if threshold == MIN_GAIN:
                require(selected == expected[model]["configuration"],
                        f"Selection disagrees with selected.json for {model}.")
            rows.append((threshold, model, selected, len(eligible), tuple(eligible)))
    grid = pd.DataFrame(rows, columns=["min_gain", "model", "selected", "eligible_count", "eligible"])
    return grid, compare_with_baseline(paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=NEW, help="Directory containing retained features.")
    args = parser.parse_args()
    grid, tests = analyze_thresholds(args.out)
    print(grid.drop(columns="eligible").to_string(index=False))
    print(tests.to_string(index=False, float_format=lambda x: f"{x:.7f}"))
