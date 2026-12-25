"""Controlled online arms using the frozen P0-5 planner and checkpoints."""
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch

from dynamic.arrivals import JobArrivalScenario
from dynamic.breakdowns import MachineBreakdownScenario
from evaluate_constrained_pilot import load_policy
from ijpr_analysis import BUDGET, ROOT, check, digest
from ijpr_repair import Case, read_case, validate
from p05.events import REPAIR_ESTIMATE, initial, observe, simulate
from p05.planner import decide, locked, publish_new
from p05.run import INPUT, OUTPUT, load, once


@lru_cache(maxsize=10)
def policy(model, train):
    name = ("base/reference_save_10_5.pt" if model == "base"
            else f"{model}/{model}_seed_{train}.pt")
    return load_policy(load(ROOT/"config.json"), torch.device("cpu"),
                       ROOT/"checkpoints"/name, 0 if model == "base" else 3)


@lru_cache(maxsize=4)
def traces(stage, seed):
    return load(INPUT/"p03"/stage/f"eval_{seed}/scenarios_and_references.json")


def context(stage, seed, i):
    entry = traces(stage, seed)[i]
    path = INPUT/"p03"/stage/"instances"/entry["file_name"]
    case = read_case(path, JobArrivalScenario.from_dict(entry["arrival"]),
                     MachineBreakdownScenario.from_dict(entry["breakdown"]))
    return path.name, case, initial(policy("base", 0), case)


def archived(stage, seed, i, m, t):
    obj = load(OUTPUT/stage/f"eval_{seed}/{i:03d}_{m}_{t}.json")
    check(digest(obj["result"]) == obj["checksum"], "P05 record checksum mismatch")
    return obj["result"]


def exact_active(world, now):
    # No future outage starts, arrivals or next-event time are exposed.
    seen, broken = observe(world, now)
    known = [[(a, b) for a, b in outages if a <= now] for outages in world.down]
    return Case(seen.jobs, seen.proc, seen.release, known), broken


def controlled(world, baseline, model, method, stream, exact):
    """Use the P05 clock even for perfect knowledge of ongoing repair end times."""
    future = set(world.release)
    for calendar in world.down:
        for start, end in calendar:
            future.update((start, end))
    ref, started, history = list(baseline), {}, []
    now = 0.
    while len(started) < len(world.jobs):
        seen, broken = (exact_active if exact else observe)(world, now)
        if len(ref) < len(seen.jobs):
            ref = publish_new(seen, now, ref)
        plan = []
        if len(seen.jobs) > len(started):
            rng = np.random.default_rng([*stream, round(now*1e6)])
            t0 = perf_counter()
            plan, source, count = decide(method, model, seen, now, ref, started, rng)
            ms = (perf_counter()-t0)*1000
            span, cost = validate(seen, plan, ref)
            history.append(dict(time=now, visible_jobs=len(seen.release), visible_ops=len(ref),
                                frozen=len(started), failed=broken, source=source, candidates=count,
                                predicted_makespan=span, predicted_cost=cost, decision_ms=ms,
                                forecast_hash=digest(plan), reference_hash=digest(ref)))
        stop = min((t for t in future if t > now), default=float("inf"))
        if broken and plan:
            stop = min(stop, now+REPAIR_ESTIMATE)
        for op, (machine, start, _) in enumerate(plan):
            if op not in started and start < stop:
                started[op] = machine, start
        if stop == float("inf"):
            check(len(started) == len(world.jobs), "Incomplete final plan")
            break
        now = stop
    fixed, _, _ = locked(world, started)
    schedule = [fixed[i] for i in range(len(world.jobs))]
    validate(Case(world.jobs, world.proc, world.release, [[] for _ in world.down]), ref, ref)
    span, cost = validate(world, schedule, ref)
    return dict(method=method, makespan=span, stability_cost=cost,
                hit_pct=100*int(cost <= BUDGET+1e-6), excess=max(0., cost-BUDGET),
                decisions=len(history), candidates=sum(x["candidates"] for x in history),
                shift_choices=sum(x["source"] == "shift" for x in history),
                decision_ms=sum(x["decision_ms"] for x in history),
                reference=ref, schedule=schedule, history=history)


def signature(info):
    return digest({**{k:v for k,v in info.items() if k not in ("history","decision_ms")},
                   "history":[{k:v for k,v in h.items() if k != "decision_ms"}
                              for h in info["history"]]})


def audit(info, world, published, method):
    check(info["method"] == method and digest(info["reference"]) == digest(published),
          "Method or reference mismatch")
    span, cost = validate(world, info["schedule"], published)
    check((span, cost, 100*int(cost <= BUDGET+1e-6), max(0., cost-BUDGET)) ==
          tuple(info[k] for k in ("makespan","stability_cost","hit_pct","excess")),
          "Realised metrics differ")
    check(len(info["history"]) == info["decisions"] and
          info["candidates"] == info["decisions"]*(1 if method=="shift" else 20),
          "Bad decision or candidate count")


def init_worker():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def worker(job):
    folder, key, stage, seed, i, t, arm, method = job
    name, world, baseline = context(stage, seed, i)
    stream = [seed, i, t]
    def create():
        model = None if method == "shift" else policy(arm if arm=="reward_only" else "main", t)
        if arm == "reward_only":
            return simulate(world, baseline, model, method, stream)
        if stage == "smoke":
            control = controlled(world, baseline, model, method, stream, False)
            check(signature(control) == signature(archived(stage, seed, i, method, t)),
                  "P05 equivalence test failed: " + name)
        return controlled(world, baseline, model, method, stream, True)
    target = folder/f"{seed}_{i:03d}_{arm}_{method}_{t}.json"
    info = once(target, create, digest([key, stage, name, seed, i, t, arm, method]))
    audit(info, world, archived(stage, seed, i, "shift", 0)["reference"], method)
    return target.name
