"""Fresh-trace test of a conditional 18+2 selector; no changes to frozen runs."""
import argparse
import fcntl
import json
import uuid
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from fallback.policy import decide, reserve_pool
from fallback.run import BASE, plan
from ijpr_analysis import (ROOT, BUDGET, BOOT_N, BOOT_SEED, METRICS, TRAIN_SEEDS,
                           EVAL, check, choose, digest, dump, grouped, scenarios, write_csv)
from ijpr_repair import read_case
from run_ijpr import files_in, publish, restore, run_or_resume, sha256, verify_stage

OUT = ROOT / "ijpr_runs/fair20_01"
STAGES = {"dev": (80, EVAL, TRAIN_SEEDS), "smoke": (4, (20320010,), TRAIN_SEEDS[:1]),
          "formal": (100, (20320110, 20320210, 20320310), TRAIN_SEEDS)}
METHODS = ("reroute20", "main20", "main18", "gated18_2", "pooled18_2")


def choices(name, seed, case, ref, pools, trains):
    routes = pools[0, 20][name,]

    def row(method, train, winner, count, outcome="baseline", ms=0.):
        decision = {k: winner[k] for k in METRICS}
        return dict(method=method, file_name=name, eval_seed=seed, train_seed=train,
                    source=winner["model"], repeat=winner["repeat"], count=count,
                    outcome=outcome, extra_ms=ms, **decision)

    def build(n):
        extra = reserve_pool(name, seed, case, ref, n)
        check(extra == routes[:n], "Mismatched repair or reference")
        return extra

    yield row("reroute20", 0, choose(routes, "BF", BUDGET), 20)
    for train in trains:
        main = pools[train, 20][name,]
        short = pools[train, 18][name,]
        check(short == main[:18], "Random streams differ between 18 and 20")
        yield row("main20", train, choose(main, "BF", BUDGET), 20)
        yield row("main18", train, choose(short, "BF", BUDGET), 18)
        best, event, ms = decide(short, build, 2)
        n = 18 if event == "not_triggered" else 20
        yield row("gated18_2", train, best, n, event, ms)
        start = perf_counter()
        pooled = choose(short + build(2), "BF", BUDGET)
        elapsed = 1000*(perf_counter()-start)
        check(best["hit_pct"] == pooled["hit_pct"] and pooled["makespan"] <= best["makespan"],
              "Invalid budget-first pooled selection")
        yield row("pooled18_2", train, pooled, 20, "always", elapsed)


def collect(stage, path, seed, settings):
    import torch
    from ijpr_experiment import make_reference
    count, _, trains = STAGES[stage]
    cfg = json.loads((ROOT/"config.json").read_text())
    device = torch.device("cpu")
    replay = stage == "dev"
    sub = (BASE/"dev" if replay else path) / f"eval_{seed}"
    trace = sub / "scenarios_and_references.json"
    if replay:
        paths, arr, fail = scenarios("dev", seed)
        saved = json.loads(trace.read_text())
        check(len(saved) == count, "Missing reference")
        for file, a, b, item in zip(paths, arr, fail, saved):
            check((item["file_name"], item["arrival"], item["breakdown"]) ==
                  (file.name, a.to_dict(), b.to_dict()), "Scenario mismatch")
        cases = [read_case(*args) for args in zip(paths, arr, fail)]
        refs = [item["reference"] for item in saved]
    else:
        sub.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=path, prefix=".partial-") as tmp:
            context = make_reference("test" if stage == "formal" else "dev",
                                     seed, count, cfg, device, Path(tmp))
            paths, _, _, cases, _, refs = context
            publish(Path(tmp), sub) if trace.exists() else (Path(tmp)/trace.name).rename(trace)
    ref_hash = sha256(trace)
    pools, timings = {}, []
    lock = settings["base_lock"] if replay else digest(settings)
    batches = [("reroute", 0, 20)] + [("main", t, n) for t in trains for n in ((20,) if replay else (18, 20))]
    for model, train, k in batches:
        cell = sub / (f"{model}_{train}" if replay else f"{model}_{train}_{k}")
        key = digest([lock, stage, seed, model, train, k, ref_hash])
        if replay:
            rows, timing = restore(cell, key)
        else:
            rows, timing = run_or_resume(cell, key, (model, train, seed, k, context, cfg, device))
        timings.append(timing)
        pools[train, k] = grouped(rows, ("file_name",))

        check(len(rows) == k*count == timing["feasible"] == timing["candidates"]
              and not timing["release_violations"],
              "Invalid feasibility report")
        check(all(r["eval_seed"] == seed and r["train_seed"] == train and r["model"] == model
                  for r in rows), "Mispaired candidates")
        for p in paths:
            check([r["repeat"] for r in pools[train, k][p.name,]] == list(range(k)), "Bad repeats")
        print(f"PASS {stage} eval={seed} {cell.name} rows={len(rows)}", flush=True)
        if replay and train:
            pools[train, 18] = {key: group[:18] for key, group in pools[train, 20].items()}
    results = []
    for p, case, ref in zip(paths, cases, refs):
        results.extend(choices(p.name, seed, case, ref, pools, trains))
    return results, timings


def analyse(stage, out, rows, timings):
    count, seeds, trains = STAGES[stage]
    check(all(1 <= r["count"] <= 20 for r in rows), "Candidate cap exceeded")
    write_csv(out / "selections.csv", rows)
    write_csv(out / "timing.csv", timings)
    groups = grouped(rows, ("method",))
    stats, blocks, contrasts = [], {}, []
    for method in METHODS:
        data = groups[method,]
        triggers = sum(r["outcome"] != "not_triggered" for r in data) if method == "gated18_2" else 0
        rescued = sum(r["outcome"] == "rescued" for r in data)
        row = dict(method=method, rows=len(data), triggers=triggers, rescued=rescued,
                   misses=sum(r["hit_pct"] == 0 for r in data),
                   mean_candidates=mean(r["count"] for r in data),
                   mean_extra_ms=mean(r["extra_ms"] for r in data),
                   **{m: mean(r[m] for r in data) for m in METRICS})
        stats.append(row)
        print(method, row)

        cases = grouped(data, ("file_name",))
        expected = trains if method != "reroute20" else (0,)
        grid = {(s, t) for s in seeds for t in expected}
        check(len(cases) == count and all(len(v) == len(grid) and
              {(r["eval_seed"], r["train_seed"]) for r in v} == grid for v in cases.values()),
              "Invalid paired grid")
        blocks[method] = np.array([[mean(r[m] for r in cases[f]) for m in METRICS]
                                   for f in sorted(cases)])
    idx = np.random.default_rng(BOOT_SEED).integers(count, size=(BOOT_N, count))
    for other in METHODS:
        if other == "gated18_2":
            continue
        diff = blocks["gated18_2"] - blocks[other]
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5], axis=0)
        for j, metric in enumerate(METRICS):
            contrasts.append(dict(left="gated18_2", right=other, metric=metric, n=count,
                                  delta=diff[:, j].mean(), ci025=lo[j], ci975=hi[j]))
    write_csv(out / "summary.csv", stats)
    write_csv(out / "contrasts.csv", contrasts)
    return dict(cells=len(timings), candidates=sum(t["candidates"] for t in timings),
                feasible=sum(t["feasible"] for t in timings), release_violations=0,
                selections=len(rows), triggers=stats[3]["triggers"], rescued=stats[3]["rescued"],
                misses=stats[3]["misses"])


def execute(stage, root, settings):
    lock = digest(settings)
    path = root / stage
    path.mkdir(exist_ok=True)
    receipt = path / "PASS.json"
    if not receipt.exists():
        rows, timings = [], []
        for seed in STAGES[stage][1]:
            data, times = collect(stage, path, seed, settings)
            rows.extend(data)
            timings.extend(times)
        with TemporaryDirectory(dir=path, prefix=".partial-") as tmp:
            summary = analyse(stage, Path(tmp), rows, timings)
            publish(Path(tmp), path / "analysis")
        pending = path / (".partial-" + uuid.uuid4().hex)
        dump(pending, dict(summary=summary, files=files_in(path), lock=lock))
        pending.rename(receipt)
    print(f"PASS {stage}: {verify_stage(path, lock)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "formal", "status"])
    args = parser.parse_args()
    root = OUT
    protocol = root / "protocol.json"
    if args.stage == "status":
        if not protocol.exists():
            print("Run prepare first")
            return
        lock = digest(json.loads(protocol.read_text()))
        for stage in STAGES:
            path = root / stage
            if (path / "PASS.json").exists():
                print(f"PASS {stage}: {verify_stage(path, lock)}")
            else:
                print(stage, "cells saved:", len(list(path.glob("eval_*/[a-z]*/complete.json"))))
        return

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running. Check progress: bash fair20/run.sh status")
        import torch
        torch.set_num_threads(1)
        print("Checking frozen inputs and development replay ...", flush=True)
        settings = dict(base=plan(), stages=STAGES, methods=METHODS, code=sha256(Path(__file__)),
                        launcher=sha256(Path(__file__).with_name("run.sh")),
                        design="Scenario replay; same base instances, new traces; cap, not equal time",
                        rule="BF18; if no hit: right shift and deterministic reroute; BF fallback")
        settings["base_lock"] = settings["base"]["base_lock"]
        if protocol.exists():
            check(digest(json.loads(protocol.read_text())) == digest(settings),
                  "Inputs changed; keep previous results separate")
        else:
            check(args.stage == "prepare", "Run prepare first")
            dump(protocol, settings)
        if args.stage == "prepare":
            execute("dev", root, settings)
            execute("smoke", root, settings)
        else:
            for stage in ("dev", "smoke"):
                verify_stage(root / stage, digest(settings))
            execute("formal", root, settings)
            print("PASS fair20:", root)


if __name__ == "__main__":
    main()
