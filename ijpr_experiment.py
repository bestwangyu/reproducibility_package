"""Fresh scenario replay. The original model, simulator, and frozen releases stay untouched."""
import gzip
import json
import time

import torch

from dynamic.breakdowns import MachineBreakdownScenario
from evaluate_constrained_pilot import evaluate, load_policy
from train_constrained_dynamic import make_environment, reference_schedules, setup_seed
from ijpr_analysis import (BUDGET, ROOT, PREFIX, candidate, check, digest, dump,
                           scenarios, write_csv, select)
from ijpr_repair import repair, read_case, validate


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def export(tensor, cases):
    schedules = []
    for batch, case in zip(tensor.detach().cpu().tolist(), cases):
        plan = []
        for placed, machine, start, end in batch[:len(case.jobs)]:
            check(placed == 1 and int(machine) == machine, "Unscheduled operation")
            plan.append((int(machine), start, end))
        schedules.append(plan)
    return schedules


def make_reference(split, seed, count, config, device, out):
    paths, arrivals, failures = scenarios(split, seed, count)
    clean = [MachineBreakdownScenario.static(5)] * count
    setup_seed(seed)
    legacy = load_policy(config, device, ROOT / "checkpoints/base/reference_save_10_5.pt", 0)
    env = make_environment(paths, arrivals, clean, config, device)
    refs = reference_schedules(legacy, env)
    check(env.validate_gantt()[0], "Infeasible no-failure reference")
    cases = [read_case(*x) for x in zip(paths, arrivals, failures)]
    plans = export(refs, cases)
    rows = []
    for path, a, b, ref in zip(paths, arrivals, failures, plans):
        validate(read_case(path, a, clean[0]), ref, ref)
        trace = dict(file_name=path.name, arrival=a.to_dict(), breakdown=b.to_dict())
        rows.append(dict(trace, scenario_sha256=digest(trace), reference=ref,
                         reference_sha256=digest(ref)))
    dump(out / "scenarios_and_references.json", rows)
    return paths, arrivals, failures, cases, refs, plans


def run_cell(folder, model, train, seed, k, context, config, device):
    paths, arrivals, failures, cases, refs, plans = context
    learned = model in PREFIX
    if learned:
        checkpoint = ROOT / f"checkpoints/{model}/{model}_seed_{train}.pt"
        policy = load_policy(config, device, checkpoint, 3,
                             "zero" if model == "makespan_only" else "full")
    records = []
    elapsed = 0.
    folder.mkdir()
    with gzip.open(folder / "plans.jsonl.gz", "xt", encoding="utf-8") as stream:
        for repeat in range(k):
            if learned:
                setup_seed(seed + 1000 + repeat)
            sync(device)
            start = time.perf_counter()
            if learned:
                env = make_environment(paths, arrivals, failures, config, device, refs, BUDGET)
                feasible, metrics = evaluate(policy, env, arrivals, BUDGET, sample=True)
                check(feasible and not any(m["release_violations"] for m in metrics),
                      f"Simulator validation failed: {folder.name} repeat {repeat}")
                batch = export(env.schedules_batch, cases)
            else:
                batch = [repair(case, ref, repeat, f"{seed}:{path.name}:{repeat}")
                         for case, ref, path in zip(cases, plans, paths)]
            sync(device)
            elapsed += time.perf_counter() - start
            check(len(batch) == len(paths), "Truncated batch")
            for i, (path, case, ref, plan) in enumerate(zip(paths, cases, plans, batch)):
                try:
                    span, cost = validate(case, plan, ref)
                    if learned:
                        m = metrics[i]
                        check(abs(span-m["makespan"]) <= 5e-5 and
                              abs(cost-m["stability_cost"]) <= 1e-5, "Objective mismatch")
                        span, cost = m["makespan"], m["stability_cost"]
                except ValueError as err:
                    raise ValueError(f"{folder} {path.name} repeat={repeat}: {err}") from err
                r = candidate(path.name, seed, model, train, repeat, span, cost)
                records.append(r)
                stream.write(json.dumps(dict(r, schedule=plan), allow_nan=False) + "\n")
            if learned and (repeat == 0 or (repeat+1) % 5 == 0):
                print(f"{folder.parent.name}/{model}_{train} repeat {repeat+1}/{k}", flush=True)
    write_csv(folder / "candidates.csv", records)
    start = time.perf_counter()
    select(records, k)
    selection_time = time.perf_counter() - start
    timing = dict(model=model, train_seed=train, eval_seed=seed, batch_size=len(paths),
                  repeats=k, candidates=len(records), feasible=len(records), release_violations=0,
                  generation_s=elapsed, selection_s=selection_time,
                  amortized_ms=1000*(elapsed+selection_time)/len(paths))
    dump(folder / "timing.json", timing)
    return records, timing
