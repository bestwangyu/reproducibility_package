#!/usr/bin/env python3
"""Cluster-bootstrap and evaluation-seed-block sensitivity analysis for P0-S."""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


TRAIN_SEEDS = (20260805, 20260807, 20260808)
EVAL_SEEDS = (20260825, 20260826, 20260827)
RULES = ("FIFO", "SPT", "MWKR", "MOR")
INSTANCES = 100
BOOTSTRAPS = 10000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", default="save")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--bootstraps", type=int, default=BOOTSTRAPS)
    return parser.parse_args()


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def bool_value(value):
    return str(value).strip().lower() in ("1", "true", "yes")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(save_dir):
    # Each method is reduced to one row per instance x evaluation seed by
    # averaging the three training seeds before cluster resampling.
    values = defaultdict(lambda: defaultdict(list))
    hashes = defaultdict(set)
    for train_seed in TRAIN_SEEDS:
        for eval_seed in EVAL_SEEDS:
            directory = save_dir / "p0t_independent_main_train{0}_eval_{1}".format(train_seed, eval_seed)
            rows = read_csv(directory / "selected_results.csv")
            for row in rows:
                unit = (eval_seed, row["file_name"])
                values["Main_Best_of_20"][unit].append(
                    (float(row["final_makespan"]), float(row["final_stability_cost"]), float(bool_value(row["final_budget_met"])))
                )
                values["Initial_Best_of_20"][unit].append(
                    (float(row["initial_makespan"]), float(row["initial_stability_cost"]), float(bool_value(row["initial_budget_met"])))
                )
            static_dir = save_dir / "p0t_independent_static_drl_train{0}_eval_{1}".format(train_seed, eval_seed)
            for row in read_csv(static_dir / "results.csv"):
                unit = (eval_seed, row["file_name"])
                values["Static_DRL_greedy"][unit].append(
                    (float(row["dynamic_makespan"]), float(row["stability_cost"]), float(bool_value(row["budget_met"])))
                )
            for directory in (directory, static_dir):
                hashes[(eval_seed, directory.name)].add(
                    (sha256_file(directory / "arrival_scenarios.json"), sha256_file(directory / "breakdown_scenarios.json"))
                )
    for eval_seed in EVAL_SEEDS:
        directory = save_dir / "p0t_independent_rules_eval_{0}".format(eval_seed)
        rows = read_csv(directory / "results.csv")
        for rule in RULES:
            for row in [item for item in rows if item["rule"] == rule]:
                unit = (eval_seed, row["file_name"])
                values[rule][unit].append(
                    (float(row["dynamic_makespan"]), float(row["stability_cost"]), float(bool_value(row["budget_met"])))
                )
    methods = ("Main_Best_of_20", "Initial_Best_of_20", "Static_DRL_greedy") + RULES
    data = {}
    for method in methods:
        if len(values[method]) != INSTANCES * len(EVAL_SEEDS):
            raise ValueError("Unexpected unit count for {0}".format(method))
        data[method] = {
            unit: tuple(statistics.fmean(item[index] for item in replicas) for index in range(3))
            for unit, replicas in values[method].items()
        }
    return data


def cluster_differences(data, baseline, metric_index):
    methods = data["Main_Best_of_20"]
    units = sorted(methods)
    grouped = defaultdict(list)
    for eval_seed, file_name in units:
        grouped[file_name].append(
            data["Main_Best_of_20"][(eval_seed, file_name)][metric_index]
            - data[baseline][(eval_seed, file_name)][metric_index]
        )
    return {name: statistics.fmean(values) for name, values in grouped.items()}


def bootstrap(values, rng, repeats):
    names = sorted(values)
    sample_means = []
    for _ in range(repeats):
        sampled = [values[names[rng.randrange(len(names))]] for _ in names]
        sample_means.append(statistics.fmean(sampled))
    sample_means.sort()
    return {
        "mean": statistics.fmean(values.values()),
        "ci95_low": sample_means[int(0.025 * repeats)],
        "ci95_high": sample_means[int(0.975 * repeats) - 1],
        "clusters": len(values),
    }


def block_summary(data, baseline, metric_index):
    rows = []
    for eval_seed in EVAL_SEEDS:
        differences = [
            data["Main_Best_of_20"][(eval_seed, name)][metric_index]
            - data[baseline][(eval_seed, name)][metric_index]
            for name in sorted({unit[1] for unit in data["Main_Best_of_20"]})
        ]
        rows.append({"eval_seed": eval_seed, "mean_difference": statistics.fmean(differences)})
    return rows


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise SystemExit("Output directory already exists: {0}".format(output_dir))
    if args.bootstraps < 1000:
        raise SystemExit("Use at least 1000 bootstrap repeats.")
    data = load_data(Path(args.save_dir))
    baselines = ("Initial_Best_of_20", "Static_DRL_greedy", "FIFO", "SPT", "MWKR", "MOR")
    metrics = (("Makespan", 0, "lower"), ("Stability cost", 1, "lower"), ("Budget met rate", 2, "higher"))
    rng = random.Random(args.seed)
    bootstrap_rows = []
    block_rows = []
    for baseline in baselines:
        for metric, index, direction in metrics:
            differences = cluster_differences(data, baseline, index)
            result = bootstrap(differences, rng, args.bootstraps)
            wins = sum((value < 0 if direction == "lower" else value > 0) for value in differences.values())
            losses = sum((value > 0 if direction == "lower" else value < 0) for value in differences.values())
            result.update({"baseline": baseline, "metric": metric, "favorable_direction": direction, "cluster_wins": wins, "cluster_losses": losses})
            bootstrap_rows.append(result)
            for row in block_summary(data, baseline, index):
                block_rows.append({"baseline": baseline, "metric": metric, **row})

    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "cluster_bootstrap.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bootstrap_rows[0])); writer.writeheader(); writer.writerows(bootstrap_rows)
    with (output_dir / "eval_seed_blocks.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(block_rows[0])); writer.writeheader(); writer.writerows(block_rows)
    all_stable = all(
        row["ci95_high"] < 0 if row["favorable_direction"] == "lower" else row["ci95_low"] > 0
        for row in bootstrap_rows if row["baseline"] != "Initial_Best_of_20" or row["metric"] != "Budget met rate"
    )
    summary = {
        "analysis": "P0-S_cluster_robustness",
        "cluster_unit": "base_instance_filename",
        "clusters": INSTANCES,
        "evaluation_seed_blocks": list(EVAL_SEEDS),
        "training_seeds_averaged_within_instance_x_eval_seed": True,
        "bootstrap_repeats": args.bootstraps,
        "bootstrap_seed": args.seed,
        "candidate_rollouts_treated_as_independent": False,
        "comparisons": len(bootstrap_rows),
        "all_reported_directions_stable_except_possible_budget_ties": all_stable,
        "passed": len(bootstrap_rows) == len(baselines) * len(metrics) and len(block_rows) == len(baselines) * len(metrics) * len(EVAL_SEEDS),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "report.md").write_text(
        "# P0-S cluster robustness\n\n"
        "Bootstrap unit is the base instance filename; the three evaluation seeds remain inside each cluster. "
        "Training seeds are averaged within each instance x evaluation-seed unit.\n\n"
        "See `cluster_bootstrap.csv` for 95% cluster-bootstrap intervals and `eval_seed_blocks.csv` "
        "for evaluation-seed block sensitivity.\n",
        encoding="utf-8",
    )
    print("clusters=100")
    print("comparisons={0}".format(len(bootstrap_rows)))
    print("bootstrap_repeats={0}".format(args.bootstraps))
    print("passed={0}".format(summary["passed"]))
    print("results: {0}".format(output_dir))
    if not summary["passed"]:
        raise SystemExit("P0-S cluster robustness failed")


if __name__ == "__main__":
    main()
