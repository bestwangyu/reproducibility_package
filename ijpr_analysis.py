"""Locked candidate replay and paired contrasts for the IJPR supplement."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from statistics import mean

import numpy as np

from dynamic.arrivals import JobArrivalGenerator
from dynamic.breakdowns import MachineBreakdownGenerator
from verify_reproduction_inputs import ROOT, TRAIN_SEEDS

EVAL = (20260825, 20260826, 20260827)
BUDGET = 1.7
THRESHOLDS = (1.5, 1.7, 2.0)
BOOT_SEED = 20260901
BOOT_N = 10000
K = 20
PREFIX = {"main": "finalenv_nominal_holdout", "reward_only": "finalenv_reward_only_holdout",
          "makespan_only": "finalenv_makespan_only_holdout"}
METRICS = ("makespan", "stability_cost", "hit_pct", "excess")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    check(rows, "No rows: " + str(path))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def scenarios(split, seed, n=None):
    dev = split == "dev"
    check(dev or split == "test", "Bad split")
    files = sorted((ROOT / ("data_dev" if dev else "data_test") / "1005").glob("*.fjs"))
    files = files[20:] if dev else files
    check(len(files) == (80 if dev else 100), "Wrong split size")
    files = files[:n]
    ag = JobArrivalGenerator(seed, 8.0)
    bg = MachineBreakdownGenerator(seed + 1, 8.0, 2.0)
    arrivals = [ag.generate(10, 6, "heldout-arrival:" + f.stem, f.stem) for f in files]
    failures = [bg.generate(5, 1, "heldout-breakdown:" + f.stem, f.stem) for f in files]
    return files, arrivals, failures


def candidate(name, seed, model, train, repeat, makespan, cost):
    check(math.isfinite(makespan) and makespan > 0 and math.isfinite(cost) and cost >= 0,
          "Invalid candidate: " + name)
    return dict(file_name=name, eval_seed=seed, model=model, train_seed=train,
                repeat=repeat, makespan=makespan, stability_cost=cost)


def choose(pool, mode, budget):
    # Same lexicographic rule as evaluate_constrained_pilot.select_sample.
    check(mode in ("BF", "MF"), "Bad selector")
    eligible = [r for r in pool if r["stability_cost"] <= budget + 1e-6]
    if mode == "BF" and not eligible:
        winner = min(pool, key=lambda r: (r["stability_cost"], r["makespan"], r["repeat"]))
    else:
        winner = min(eligible if mode == "BF" else pool,
                     key=lambda r: (r["makespan"], r["stability_cost"], r["repeat"]))
    cost = winner["stability_cost"]
    return dict(winner, selector=mode, budget=budget, pool_size=len(pool),
                hit_pct=100 * int(cost <= budget + 1e-6), excess=max(0., cost - budget),
                n_within_budget=len(eligible))


def grouped(records, fields):
    result = defaultdict(list)
    for row in records:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def select(records, k, sensitivity=False):
    chosen = []
    for key, pool in grouped(records, ("file_name", "eval_seed", "model", "train_seed")).items():
        model = key[2]
        expected = 1 if model == "shift" else k
        check(sorted(r["repeat"] for r in pool) == list(range(expected)), "Bad repeats " + str(key))
        chosen.append(choose(pool, "BF", BUDGET))
        if model != "shift":
            chosen.append(choose(pool, "MF", BUDGET))
        if sensitivity and model == "main":
            chosen.extend(choose(pool, "BF", b) for b in THRESHOLDS if b != BUDGET)
    return chosen


def archived_cell(split, model, train, seed):
    dev = split == "dev"
    prefix = PREFIX[model] if dev else "p0t_independent_main"
    cell = ROOT / "archived_pools" / f"{prefix}_train{train}_eval_{seed}"
    paths, arr, brk = scenarios(split, seed)
    n = len(paths)
    names = [f.name for f in paths]
    for filename, events in (("arrival", arr), ("breakdown", brk)):
        content = json.loads((cell / (filename + "_scenarios.json")).read_text())
        check(content["scenarios"] == [e.to_dict() for e in events], f"Scenario mismatch: {cell}/{filename}")
    config = json.loads((cell / "summary.json").read_text())
    ppo = model == "makespan_only"
    expected = dict(passed=True, instances=n, offset=20 if dev else 0, budget=BUDGET,
                    budget_repair=False, sample_repeats=K, sampled_rows=n*K, sampled_feasible=True,
                    release_violations=0, sampled_release_violations=0,
                    stability_context_mode="zero" if ppo else "full",
                    selection_mode="makespan_only" if ppo else "budget_first")
    for key, value in expected.items():
        check(config.get(key) == value, f"Bad {key}: {cell}")
    records = []
    for item in read_csv(cell / "sampled_results.csv"):
        row = candidate(item["file_name"], seed, model, train, int(item["repeat"]),
                        float(item["final_makespan"]), float(item["final_stability_cost"]))
        check(int(item["release_violations"]) == 0 and
              item["final_budget_met"] == str(row["stability_cost"] <= BUDGET + 1e-6),
              f"Candidate flags: {cell}/{row}")
        records.append(row)
    original = read_csv(cell / "selected_results.csv")
    check([r["file_name"] for r in original] == names and len(records) == n*K, f"Cell size: {cell}")
    groups = grouped(records, ("file_name",))
    for item in original:
        pool = groups[(item["file_name"],)]
        check(sorted(r["repeat"] for r in pool) == list(range(K)), f"Repeats: {cell}/{item}")
        best = choose(pool, "MF" if ppo else "BF", BUDGET)
        check(all(float(item["final_"+k]) == best[k] for k in METRICS[:2])
              and item["final_budget_met"] == str(bool(best["hit_pct"])), f"Selection: {cell}/{item}")
    return records


def report(out, rows, seeds, names, models, train_seeds, resamples):
    """Match training-averaged outcomes by scenario, then bootstrap instance means."""
    write_csv(out / "selections.csv", rows)
    summaries, blocks, contrasts, cells = [], {}, [], []
    methods = grouped(rows, ("model", "selector", "budget"))
    check({key[0] for key in methods} == set(models), "Missing methods")
    for (model, mode, budget), group in methods.items():
        trains = (0,) if model in ("shift", "reroute") else train_seeds
        grid = {(f, s, t) for f in names for s in seeds for t in trains}
        actual = {(r["file_name"], r["eval_seed"], r["train_seed"]) for r in group}
        check(actual == grid and len(grid) == len(group), "Unpaired data: " + model)
        label = f"{model}_{mode}_{budget}"
        summaries.append(dict(method=label, instances=len(names), scenarios=len(seeds)*len(names),
                              rows=len(group), **{k: mean(r[k] for r in group) for k in METRICS}))
        by_case = grouped(group, ("file_name", "eval_seed"))
        block = []
        for f in names:
            values = []
            for seed in seeds:
                point = [mean(r[k] for r in by_case[f, seed]) for k in METRICS]
                cells.append(dict(method=label, file_name=f, eval_seed=seed, **dict(zip(METRICS, point))))
                values.append(point)
            block.append(np.mean(values, axis=0))
        blocks[label] = np.asarray(block)
    write_csv(out / "summary.csv", summaries)
    write_csv(out / "paired_units.csv", cells)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(len(names), size=(resamples, len(names)))
    pairs = [("main_BF_1.7", label) for label in blocks if label != "main_BF_1.7"]
    for model in models:
        if model not in ("main", "shift"):
            pairs.extend([("main_MF_1.7", model + "_MF_1.7"),
                          (model + "_BF_1.7", model + "_MF_1.7")])
    for left, right in pairs:
        diff = blocks[left] - blocks[right]
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5], axis=0)
        for j, metric in enumerate(METRICS):
            contrasts.append(dict(left=left, right=right, metric=metric, n_clusters=len(names),
                                  mean_delta=diff[:, j].mean(), ci025=lo[j], ci975=hi[j],
                                  resamples=resamples, bootstrap_seed=BOOT_SEED))
    write_csv(out / "contrasts.csv", contrasts)
    return summaries
