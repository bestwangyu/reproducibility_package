#!/usr/bin/env python3
"""Reanalyse the 24 development-set contrasts with the base instance as the unit."""
from __future__ import annotations
import argparse
import csv
import json
import math
import platform
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/statistics/paired_unit_observations.csv"
DEFAULT_OUTPUT = ROOT / "results/statistics/major6_instance_cluster"
N_BOOT = 10000
BOOT_SEED = 20260901
EVAL_SEEDS = {"20260825", "20260826", "20260827"}
EXPECTED_INSTANCES = 80
METHODS = (
    "Main_Best_of_20", "Initial_Best_of_20", "Static_DRL_greedy",
    "FIFO", "SPT", "MWKR", "MOR", "Reward_only_Best_of_20",
    "Zero_context_Best_of_20",
)
BASELINES = METHODS[1:]
METRICS = ("makespan", "stability_cost", "budget_met_rate")

def read():
    with SOURCE.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    names = sorted({r["file_name"] for r in rows})
    assert len(names) == EXPECTED_INSTANCES, (len(names), names)
    assert {r["eval_seed"] for r in rows} == EVAL_SEEDS
    assert len(rows) == len(METHODS) * EXPECTED_INSTANCES * len(EVAL_SEEDS)
    by = defaultdict(list)
    for r in rows:
        key = (r["method"], r["file_name"])
        by[key].append(r)
    for method in METHODS:
        for name in names:
            reps = by[(method, name)]
            assert len(reps) == 3
            assert {r["eval_seed"] for r in reps} == EVAL_SEEDS
            train_reps = {int(r["training_seed_replicates"]) for r in reps}
            expected = 1 if method in {"FIFO", "SPT", "MWKR", "MOR"} else 3
            assert train_reps == {expected}, (method, name, train_reps)
    return rows, names, by

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT,
        help="new output directory (relative paths are resolved from the project root)",
    )
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if output.exists():
        raise SystemExit(
            f"Output directory already exists: {output}\n"
            "Choose a new path with --output-dir; existing results are never overwritten."
        )

    source_rows, names, by = read()
    agg = {}
    obs = []
    for method in METHODS:
        agg[method] = {}
        for name in names:
            rr = by[(method, name)]
            values = {m: statistics.fmean(float(r[m]) for r in rr) for m in METRICS}
            assert all(math.isfinite(v) for v in values.values())
            agg[method][name] = values
            obs.append({"file_name": name, "method": method,
                        "scenario_replicates": 3,
                        "training_seed_replicates": 1 if method in {"FIFO", "SPT", "MWKR", "MOR"} else 3,
                        **values})

    # Resample whole base instances. Reuse these cluster draws across all paired
    # contrasts and endpoints; each draw keeps all paired methods aligned.
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(names), size=(N_BOOT, len(names)))
    results = []
    for baseline in BASELINES:
        for metric in METRICS:
            diff = np.array([agg["Main_Best_of_20"][name][metric] -
                             agg[baseline][name][metric] for name in names], dtype=float)
            assert diff.shape == (EXPECTED_INSTANCES,)
            if np.all(np.abs(diff) <= 1e-12):
                p = 1.0
            else:
                p = float(stats.wilcoxon(diff, zero_method="wilcox",
                                         correction=False, alternative="two-sided",
                                         method="auto").pvalue)
            boot = diff[draws].mean(axis=1)
            ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
            sd = statistics.stdev(diff.tolist())
            mean_diff = statistics.fmean(diff.tolist())
            favourable = metric != "budget_met_rate"
            wins = sum(x < -1e-12 if favourable else x > 1e-12 for x in diff)
            losses = sum(x > 1e-12 if favourable else x < -1e-12 for x in diff)
            results.append({
                "baseline": baseline, "metric": metric, "n_base_instances": len(names),
                "mean_main": statistics.fmean(agg["Main_Best_of_20"][n][metric] for n in names),
                "mean_baseline": statistics.fmean(agg[baseline][n][metric] for n in names),
                "mean_paired_difference_main_minus_baseline": mean_diff,
                "ci95_percentile_bootstrap_low": float(ci_low),
                "ci95_percentile_bootstrap_high": float(ci_high),
                "wilcoxon_two_sided_p": p, "holm_adjusted_p": None,
                "paired_dz": mean_diff / sd if sd > 1e-12 else 0.0,
                "n_zero_differences": int(np.sum(np.abs(diff) <= 1e-12)),
                "n_nonzero_differences": int(np.sum(np.abs(diff) > 1e-12)),
                "main_favourable": wins,
                "ties": len(diff)-wins-losses, "main_unfavourable": losses,
            })
    ordered = sorted(range(len(results)), key=lambda i: results[i]["wilcoxon_two_sided_p"])
    running = 0.0
    for rank, index in enumerate(ordered):
        running = max(running, min(1.0, (len(results)-rank) *
                                   results[index]["wilcoxon_two_sided_p"]))
        results[index]["holm_adjusted_p"] = running

    output.mkdir(parents=True, exist_ok=False)
    with (output / "paired_instance_observations.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(obs[0])); w.writeheader(); w.writerows(obs)
    with (output / "paired_instance_comparisons.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    summary = {
        "analysis": "Major 6 reanalysis; development/validation set",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_rows": len(source_rows),
        "methods": len(METHODS),
        "base_instances": len(names),
        "scenario_replicates_per_instance": 3,
        "training_replicates_averaged_within_instance_scenario": 3,
        "independent_unit": "base instance",
        "paired_units_per_comparison": len(names),
        "inferential_family": "8 baselines x 3 outcomes = 24 tests",
        "continuous_ci": "pointwise two-sided 95% percentile bootstrap CI of the mean paired difference; resample base instances; no multiplicity adjustment applied to CIs",
        "bootstrap_resamples": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "test": "two-sided Wilcoxon signed-rank across instance-level paired differences; zero differences excluded (zero_method=wilcox); continuity correction disabled; method=auto",
        "effect_size": "paired dz = mean paired difference / sample SD of paired differences",
        "multiple_testing": "Holm correction across all 24 development-set tests",
        "software": {
            "python": platform.python_version(),
            "scipy": stats.__version__ if hasattr(stats, "__version__") else __import__("scipy").__version__,
            "numpy": np.__version__,
        },
        "candidate_rollouts_treated_as_independent": False,
        "passed": len(results) == 24 and all(r["n_base_instances"] == 80 for r in results),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
