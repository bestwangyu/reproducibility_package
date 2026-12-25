"""Frozen independent case generation and paired design for the two extensions."""
import json
import random
from pathlib import Path
from statistics import mean

import numpy as np

from dynamic.arrivals import JobArrivalGenerator
from dynamic.breakdowns import MachineBreakdownGenerator, MachineBreakdownScenario
from ijpr_analysis import (ROOT, TRAIN_SEEDS, BUDGET, BOOT_N, BOOT_SEED, METRICS, check,
                           grouped, choose, digest, dump, read_csv, write_csv)
from ijpr_repair import read_case, validate
from .rules import RULES

STAGES = {"smoke": (4, 20330001, (20330010,), TRAIN_SEEDS[:1]),
          "formal": (100, 20330002, (20330110, 20330210, 20330310), TRAIN_SEEDS)}
BASES = ("shift", "route", "repair2")
# Number of learned candidates followed by indices in the deterministic repair pool.
MIX = {"main20": (20, ()), "main19": (19, ()), "main18": (18, ()),
       "shift19": (19, (0,)), "route19": (19, (1,)), "shift18": (18, (0,)),
       "route18": (18, (1,)), "pooled18_2": (18, (0, 1))}
METHODS = {"p02": RULES + ("rules7", "rules7_shift", "rules7_repairs"),
           "p03": BASES + tuple(MIX)}
PAIRS = [("shift19", "pooled18_2"), ("shift19", "main20"), ("pooled18_2", "main20"),
         ("shift19", "main19"), ("pooled18_2", "shift18"), ("pooled18_2", "route18"),
         ("shift19", "route19"), ("shift19", "shift"), ("pooled18_2", "repair2")]


def instance_inputs(stage, folder):
    # CaseGenerator uses Python's process-global random stream.
    from train_constrained_dynamic import setup_seed
    from env.case_generator import CaseGenerator
    n, seed, _, _ = STAGES[stage]
    setup_seed(seed)
    folder.mkdir(exist_ok=True)
    def signature(lines):
        return digest([list(map(int, line.split())) for line in lines[1:] if line.strip()])
    previous = {signature(p.read_text().splitlines()) for split in ("data_dev", "data_test")
                for p in (ROOT / split / "1005").glob("*.fjs")}
    paths = []
    for i in range(n):
        generator = CaseGenerator(10, 5, 4, 6, flag_same_opes=False)
        lines = generator.get_case(i)[0]
        key = signature(lines)
        check(key not in previous, "Duplicate or overlapping case")
        previous.add(key)
        path = folder / f"confirm_{seed}_{i:03d}.fjs"
        if not path.exists():
            with path.open("x") as stream:
                stream.writelines(lines)
        check(path.read_text() == "".join(lines), "Instance changed: " + path.name)
        paths.append(path)
    return paths


def reference(paths, seed, config, device, target):
    from ijpr_experiment import export, load_policy
    from train_constrained_dynamic import make_environment, reference_schedules, setup_seed
    ag, bg = JobArrivalGenerator(seed, 8.), MachineBreakdownGenerator(seed+1, 8., 2.)
    arrivals = [ag.generate(10, 6, "arrival:"+p.stem, p.stem) for p in paths]
    failures = [bg.generate(5, 1, "failure:"+p.stem, p.stem) for p in paths]
    clean = [MachineBreakdownScenario.static(5)] * len(paths)
    setup_seed(seed)
    legacy = load_policy(config, device, ROOT/"checkpoints/base/reference_save_10_5.pt", 0)
    env = make_environment(paths, arrivals, clean, config, device)
    refs = reference_schedules(legacy, env)
    check(env.validate_gantt()[0], "Bad reference")
    cases = [read_case(*x) for x in zip(paths, arrivals, failures)]
    plans = export(refs, cases)
    traces = []
    for p, a, b, ref in zip(paths, arrivals, failures, plans, strict=True):
        validate(read_case(p, a, clean[0]), ref, ref)
        traces.append(dict(file_name=p.name, arrival=a.to_dict(), breakdown=b.to_dict(), reference=ref))
    if target.exists():
        check(digest(json.loads(target.read_text())) == digest(traces), "Reference changed")
    else:
        dump(target, traces)
    return paths, arrivals, failures, cases, refs, plans


def select(task, name, seed, pools, trains):
    def row(label, pool, train=0):
        check(0 < len(pool) <= 20, "Candidate cap")
        winner = choose(pool, "BF", BUDGET)
        return dict(method=label, file_name=name, eval_seed=seed, train_seed=train,
                    source=winner["model"], repeat=winner["repeat"], count=len(pool),
                    **{k: winner[k] for k in METRICS})
    repairs = pools["reroute", 0][name,]
    if task == "p02":
        rules = [pools[label, 0][name,][0] for label in RULES]
        for label, r in zip(RULES, rules):
            yield row(label, [r])
        yield row("rules7", rules)
        yield row("rules7_shift", rules+repairs[:1])
        yield row("rules7_repairs", rules+repairs)
    else:
        yield row("shift", repairs[:1])
        yield row("route", repairs[1:])
        yield row("repair2", repairs)
        for train in trains:
            main = pools["main", train][name,]
            for label, (k, indices) in MIX.items():
                yield row(label, main[:k]+[repairs[i] for i in indices], train)


def analyse(folder, rows, methods, pairs, stage):
    n, _, seeds, trains = STAGES[stage]
    groups = grouped(rows, ("method",))
    check(set(groups) == {(m,) for m in methods}, "Methods missing")
    stats, arrays, contrasts = [], {}, []
    names = sorted({r["file_name"] for r in rows})
    check(len(names) == n, "Wrong instance count")
    for m in methods:
        data = groups[m,]
        cases = grouped(data, ("file_name",))
        grid = {(s,t) for s in seeds for t in (trains if m in MIX else (0,))}
        for name in names:
            part = cases[name,]
            check(len(part) == len(grid) and {(int(r["eval_seed"]),int(r["train_seed"]))
                  for r in part} == grid, "Unpaired rows: " + m)
        stats.append(dict(method=m, instances=n, rows=len(data),
                          candidates=mean(int(r["count"]) for r in data),
                          misses=sum(float(r["hit_pct"]) == 0 for r in data),
                          **{k: mean(float(r[k]) for r in data) for k in METRICS}))
        arrays[m] = np.array([[mean(float(r[k]) for r in cases[name,]) for k in METRICS]
                              for name in names])
    write_csv(folder/"summary.csv", stats)
    idx = np.random.default_rng(BOOT_SEED).integers(n, size=(BOOT_N if stage=="formal" else 50,n))
    for left, right in pairs:
        d = arrays[left] - arrays[right]
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5,97.5], axis=0)
        for j,k in enumerate(METRICS):
            contrasts.append(dict(left=left, right=right, metric=k, n_instances=n,
                                  delta=d[:,j].mean(), ci025=lo[j], ci975=hi[j],
                                  resamples=len(idx), seed=BOOT_SEED))
    write_csv(folder/"contrasts.csv", contrasts)
