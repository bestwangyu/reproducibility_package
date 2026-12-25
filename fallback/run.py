"""Evaluate conditional repair without changing the archived simulator or policies."""
import argparse
import fcntl
import json
import platform
import re
import uuid
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from ijpr_analysis import (ROOT, EVAL, TRAIN_SEEDS, K, BUDGET, BOOT_N, BOOT_SEED,
                           METRICS, grouped, check, dump, digest, write_csv, scenarios)
from ijpr_repair import read_case
from run_ijpr import (verify_stage, manifest, verify_inputs, sha256, files_in,
                      restore, run_or_resume, publish)
from .policy import comparisons

BASE = ROOT / "ijpr_runs/mac_01"
NEW = (20310110, 20310210, 20310310)
STAGES = {"dev": (80, EVAL, TRAIN_SEEDS, K), "smoke": (4, (20310010,), TRAIN_SEEDS[:1], 2),
          "formal": (100, NEW, TRAIN_SEEDS, K)}
METHODS = ("shift", "reroute", "main", "gated_shift", "gated_reroute", "capped_shift")


def plan():
    import torch
    old = json.loads((BASE / "protocol.json").read_text())
    check(old["sha256"] == manifest(), "Base files differ from mac_01")
    verify_stage(BASE / "dev", digest(old))
    return dict(version=1, base_lock=digest(old), inputs=verify_inputs(), device="cpu",
                dev_sha256=sha256(BASE / "dev/PASS.json"), stages=STAGES, methods=METHODS,
                budget=BUDGET, scenario=old["scenario"], bootstrap=[BOOT_SEED, BOOT_N],
                python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                extension={p.name: sha256(p) for p in sorted((ROOT/"fallback").glob("*.py"))})


def collect(stage, folder, seed, cfg, lock):
    from pathlib import Path
    import torch
    from ijpr_experiment import make_reference
    count, _, trains, k = STAGES[stage]
    replay = stage == "dev"
    sub = (BASE / "dev" if replay else folder) / f"eval_{seed}"
    device = torch.device("cpu")
    trace = sub / "scenarios_and_references.json"
    if replay:
        paths, arr, fail = scenarios("dev", seed)
        saved = json.loads(trace.read_text())
        check(len(saved) == count, "Missing reference")
        for path, a, b, item in zip(paths, arr, fail, saved):
            check((item["file_name"], item["arrival"], item["breakdown"]) ==
                  (path.name, a.to_dict(), b.to_dict()), "Scenario mismatch")
        cases = [read_case(*args) for args in zip(paths, arr, fail)]
        refs = [item["reference"] for item in saved]
    else:
        sub.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=folder, prefix=".partial-") as tmp:
            context = make_reference("test" if stage == "formal" else "dev",
                                     seed, count, cfg, device, Path(tmp))
            paths, _, _, cases, _, refs = context
            publish(Path(tmp), sub) if trace.exists() else (Path(tmp)/trace.name).rename(trace)
    ref_hash = sha256(trace)
    pools, timings = {}, []
    for model, train in [("reroute", 0)] + [("main", t) for t in trains]:
        cell = sub / f"{model}_{train}"
        key = digest([lock, stage, seed, model, train, k, ref_hash])
        if replay:
            rows, timing = restore(cell, key)
        else:
            rows, timing = run_or_resume(cell, key, (model, train, seed, k, context, cfg, device))
        timings.append(timing)
        pools[train] = grouped(rows, ("file_name",))

        check(len(rows) == k*count == timing["feasible"] and not timing["release_violations"],
              "Invalid feasibility report")
        check(all(r["eval_seed"] == seed and r["train_seed"] == train and r["model"] == model
                  for r in rows), "Mispaired candidates")
        for p in paths:
            check([r["repeat"] for r in pools[train][p.name,]] == list(range(k)), "Bad repeats")
        print(f"PASS {stage} eval={seed} {cell.name} rows={len(rows)}", flush=True)
    results = []
    for p, case, ref in zip(paths, cases, refs):
        main = {t: pools[t][p.name,] for t in trains}
        results.extend(comparisons(p.name, seed, case, ref, main, pools[0][p.name,], k))
    return results, timings


def analyse(stage, out, rows, timings):
    count, seeds, trains, k = STAGES[stage]
    write_csv(out / "selections.csv", rows)
    write_csv(out / "timing.csv", timings)
    groups = grouped(rows, ("method",))
    stats, blocks, contrasts = [], {}, []
    for method in METHODS:
        data = groups[method,]
        triggers = sum(bool(r["extra_candidates"]) for r in data)
        rescued = sum(r["outcome"] == "rescued" for r in data)
        row = dict(method=method, rows=len(data), triggers=triggers, rescued=rescued,
                   misses=sum(r["hit_pct"] == 0 for r in data),
                   mean_candidates=mean(r["total_candidates"] for r in data),
                   mean_extra_ms=mean(r["extra_ms"] for r in data),
                   **{m: mean(r[m] for r in data) for m in METRICS})
        stats.append(row)
        print(method, row)

        cases = grouped(data, ("file_name",))
        expected = trains if method not in ("shift", "reroute") else (0,)
        grid = {(s, t) for s in seeds for t in expected}
        check(len(cases) == count and all(len(v) == len(grid) and
              {(r["eval_seed"], r["train_seed"]) for r in v} == grid for v in cases.values()),
              "Invalid paired grid")
        blocks[method] = np.array([[mean(r[m] for r in cases[f]) for m in METRICS]
                                   for f in sorted(cases)])
    idx = np.random.default_rng(BOOT_SEED).integers(count, size=(BOOT_N, count))
    for other in METHODS:
        if other == "gated_reroute":
            continue
        diff = blocks["gated_reroute"] - blocks[other]
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5], axis=0)
        for j, metric in enumerate(METRICS):
            contrasts.append(dict(left="gated_reroute", right=other, metric=metric, n=count,
                                  delta=diff[:, j].mean(), ci025=lo[j], ci975=hi[j]))
    write_csv(out / "summary.csv", stats)
    write_csv(out / "contrasts.csv", contrasts)
    return dict(cells=len(timings), candidates=sum(t["candidates"] for t in timings),
                selections=len(rows), triggers=stats[4]["triggers"], rescued=stats[4]["rescued"],
                misses=stats[4]["misses"])


def execute(stage, root, settings):
    lock = digest(settings)
    path = root / stage
    path.mkdir(exist_ok=True)
    receipt = path / "PASS.json"
    if not receipt.exists():
        cfg = json.loads((ROOT / "config.json").read_text())
        rows, timings = [], []
        for seed in STAGES[stage][1]:
            data, times = collect(stage, path, seed, cfg,
                                  settings["base_lock"] if stage == "dev" else lock)
            rows.extend(data)
            timings.extend(times)
        with TemporaryDirectory(dir=path, prefix=".partial-") as tmp:
            from pathlib import Path
            summary = analyse(stage, Path(tmp), rows, timings)
            publish(Path(tmp), path / "analysis")
        pending = path / (".partial-" + uuid.uuid4().hex)
        dump(pending, dict(summary=summary, files=files_in(path), lock=lock))
        pending.rename(receipt)
    print(f"PASS {stage}: {verify_stage(path, lock)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "formal", "status"])
    parser.add_argument("--run", default="fallback_01")
    args = parser.parse_args()
    check(re.fullmatch(r"fallback_[a-zA-Z0-9_-]+", args.run), "Use fallback_*")
    root = ROOT / "ijpr_runs" / args.run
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
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import torch
        torch.set_num_threads(1)
        settings = plan()
        if protocol.exists():
            check(digest(json.loads(protocol.read_text())) == digest(settings),
                  "Inputs changed; use a new FALLBACK_RUN and prepare again")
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
            print("PASS fallback:", root)


if __name__ == "__main__":
    main()
