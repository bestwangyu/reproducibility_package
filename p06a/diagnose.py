"""Read-only P0-6A diagnosis of online decisions in the frozen P0-5 runs.

The saved history contains only the selected candidate's forecast, not the
complete candidate pool. This script compares that saved winner with a
reconstructed right-shift schedule at the same observation and compares the
realised starts before the next event with right-shift starts. It does not
replay or retrain a policy.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from dynamic.arrivals import JobArrivalScenario
from dynamic.breakdowns import MachineBreakdownScenario
from ijpr_analysis import ROOT, BUDGET, BOOT_SEED, BOOT_N, check, digest, dump, write_csv
from ijpr_repair import read_case, validate, EPS
from p05.events import observe, REPAIR_ESTIMATE
from p05.planner import shift
from run_ijpr import verify_stage, verify_inputs


INPUT = ROOT / "ijpr_runs/p05_online_01"
CONFIRM = ROOT / "ijpr_runs/confirmation_01"
METHODS = ("shift", "main20", "shift19")
GRAPH_METHODS = ("main20", "shift19")
SUMMARY_METRICS = (
    "graph_selected_same_prefix_pct",
    "graph_forecast_makespan_delta",
    "graph_forecast_cost_delta",
    "graph_selected_within_budget_pct",
    "graph_changed_operations_per_decision",
)


def load(path):
    return json.loads(path.read_text())


def near(a, b, tol=1e-7):
    return abs(float(a) - float(b)) <= tol


def event_type(case, now, previous, previous_failed, currently_failed):
    labels = []
    if near(now, 0.0):
        labels.append("initial")
    if any(near(t, now) for t in case.release):
        labels.append("job_arrival")
    if any(near(a, now) for outages in case.down for a, _ in outages):
        labels.append("failure_start")
    if any(near(b, now) for outages in case.down for _, b in outages):
        labels.append("repair_completion")
    if (previous is not None and previous_failed and currently_failed
            and near(now, previous + REPAIR_ESTIMATE)
            and not any(near(t, now) for t in case.release)
            and not any(near(x, now) for outages in case.down for pair in outages for x in pair)):
        labels.append("repair_forecast_expiry")
    return "+".join(labels) if labels else "unclassified_event"


def start_prefix(schedule, visible_ops, now, stop):
    """Operations started in [now, stop) from the currently visible prefix."""
    return [(i, int(m), float(s)) for i, (m, s, _) in enumerate(schedule[:visible_ops])
            if s >= now and s < stop]


def compare_prefix(left, right):
    left_map = {i: (m, s) for i, m, s in left}
    right_map = {i: (m, s) for i, m, s in right}
    ids = set(left_map) | set(right_map)
    same_ids = set(left_map) == set(right_map)
    same = same_ids and all(left_map[i][0] == right_map[i][0]
                            and near(left_map[i][1], right_map[i][1], EPS) for i in left_map)
    changed = sum(i not in left_map or i not in right_map
                  or left_map[i][0] != right_map[i][0]
                  or not near(left_map[i][1], right_map[i][1], EPS) for i in ids)
    return same, changed, len(set(left_map) - set(right_map)), len(set(right_map) - set(left_map))


def graph_choice_reason(graph_span, graph_cost, shift_span, shift_cost):
    """Describe the pairwise budget-first rule for an already-selected graph winner."""
    tol = 1e-9
    threshold = BUDGET + 1e-6
    graph_ok = graph_cost <= threshold
    shift_ok = shift_cost <= threshold
    if graph_ok and not shift_ok:
        reason = "graph_only_within_budget"
    elif graph_ok and shift_ok:
        if graph_span < shift_span - tol:
            reason = "both_within_budget_graph_lower_predicted_makespan"
        elif near(graph_span, shift_span, tol) and graph_cost <= shift_cost + tol:
            reason = "both_within_budget_graph_tie_or_lower_cost"
        else:
            raise ValueError("Saved graph winner ranks behind the right-shift candidate")
    elif not graph_ok and not shift_ok:
        if graph_cost < shift_cost - tol:
            reason = "both_over_budget_graph_lower_predicted_cost"
        elif near(graph_cost, shift_cost, tol) and graph_span <= shift_span + tol:
            reason = "both_over_budget_graph_tie_or_lower_makespan"
        else:
            raise ValueError("Saved graph winner ranks behind the right-shift candidate")
    else:
        raise ValueError("A budget-infeasible graph cannot outrank a feasible right-shift candidate")
    return reason, graph_ok, shift_ok


def bootstrap_tables(instance_rows, output):
    names = sorted({r["file_name"] for r in instance_rows})
    check(len(names) == 100, "P0-6A expects 100 paired base instances")
    rng = np.random.default_rng(BOOT_SEED)
    draw = rng.integers(0, len(names), size=(BOOT_N, len(names)))
    # The instance is the cluster and bootstrap unit.
    values = defaultdict(dict)
    for row in instance_rows:
        values[row["method"], row["metric"]][row["file_name"]] = float(row["value"])
    result = []
    for method in GRAPH_METHODS:
        for metric in SUMMARY_METRICS:
            vector = np.array([values[method, metric][name] for name in names])
            interval = np.percentile(vector[draw].mean(axis=1), [2.5, 97.5])
            result.append(dict(comparison="within_method", left=method, right="",
                               metric=metric, instances=len(names), estimate=vector.mean(),
                               ci025=interval[0], ci975=interval[1],
                               bootstrap_resamples=BOOT_N, bootstrap_seed=BOOT_SEED))
    for metric in SUMMARY_METRICS:
        delta = np.array([values["shift19", metric][name] - values["main20", metric][name]
                          for name in names])
        interval = np.percentile(delta[draw].mean(axis=1), [2.5, 97.5])
        result.append(dict(comparison="paired_difference", left="shift19", right="main20",
                           metric=metric, instances=len(names), estimate=delta.mean(),
                           ci025=interval[0], ci975=interval[1],
                           bootstrap_resamples=BOOT_N, bootstrap_seed=BOOT_SEED))
    write_csv(output / "cluster_bootstrap.csv", result)


def run_diagnostic(output):
    spec = load(INPUT / "protocol.json")
    lock = digest(spec)
    p05_summary = verify_stage(INPUT / "formal", lock)
    confirm_protocol = load(CONFIRM / "protocol.json")
    verify_stage(CONFIRM / "p03/formal", digest(confirm_protocol))
    check(p05_summary["instances"] == 100 and p05_summary["scenarios"] == 300,
          "Unexpected P0-5 formal dimensions")
    check(p05_summary["runs"] == 2100 and p05_summary["feasible"] == 2100,
          "P0-5 formal receipt does not show 2,100 feasible runs")
    check(spec["inputs"] == verify_inputs(), "Frozen input manifest changed")
    for name, sha in spec["code"].items():
        current = hashlib.sha256((ROOT / "p05" / name).read_bytes()).hexdigest()
        check(current == sha, "P0-5 code changed: " + name)

    base = CONFIRM / "p03/formal"
    rows = []
    scenario_rows = defaultdict(list)
    run_groups = defaultdict(list)
    type_groups = defaultdict(list)
    for seed in spec["stages"]["formal"][2]:
        traces = load(base / f"eval_{seed}/scenarios_and_references.json")
        check(len(traces) == 100, "Missing frozen scenario traces")
        for index, item in enumerate(traces):
            name = item["file_name"]
            case = read_case(base / "instances" / name,
                             JobArrivalScenario.from_dict(item["arrival"]),
                             MachineBreakdownScenario.from_dict(item["breakdown"]))
            for method, train in [("shift", 0)] + [
                    (m, t) for t in spec["stages"]["formal"][3] for m in GRAPH_METHODS]:
                path = INPUT / f"formal/eval_{seed}/{index:03d}_{method}_{train}.json"
                saved = load(path)
                key = digest([lock, "formal", name, seed, train, method])
                check(saved["key"] == key and digest(saved["result"]) == saved["checksum"],
                      "P0-5 result checksum/key mismatch: " + str(path))
                info = saved["result"]
                schedule, reference = info["schedule"], info["reference"]
                span, cost = validate(case, schedule, reference)
                check((span, cost) == (info["makespan"], info["stability_cost"]),
                      "Saved P0-5 schedule metric mismatch")
                history = info["history"]
                check(len(history) == info["decisions"], "Decision history length mismatch")
                previous_time = None
                previous_failed = False
                key_run = (method, name, seed, train)
                for j, item_h in enumerate(history):
                    now = float(item_h["time"])
                    check(previous_time is None or now > previous_time,
                          "Decision times are not strictly increasing")
                    stop = float(history[j + 1]["time"]) if j + 1 < len(history) else math.inf
                    observed, failed = observe(case, now)
                    nvis = len(observed.jobs)
                    ref = reference[:nvis]
                    check(item_h["visible_ops"] == nvis and item_h["visible_jobs"] == len(observed.release),
                          "Visible-state count mismatch")
                    check(item_h["reference_hash"] == digest(ref), "Reference prefix hash mismatch")
                    started = {i: (int(m), float(s)) for i, (m, s, _) in enumerate(schedule)
                               if i < nvis and s < now}
                    check(item_h["frozen"] == len(started), "Frozen-operation count mismatch")
                    check(item_h["candidates"] == (1 if method == "shift" else 20),
                          "Candidate count differs from the locked P0-5 protocol")
                    right = shift(observed, now, ref, started)
                    right_span, right_cost = validate(observed, right, ref)
                    actual_prefix = start_prefix(schedule, nvis, now, stop)
                    right_prefix = start_prefix(right, nvis, now, stop)
                    same, changed, selected_only, shift_only = compare_prefix(actual_prefix, right_prefix)
                    source = item_h["source"]
                    check(source in ("graph", "shift"), "Unknown selected source")
                    selected_span = float(item_h["predicted_makespan"])
                    selected_cost = float(item_h["predicted_cost"])
                    if source == "shift":
                        check(item_h["forecast_hash"] == digest(right),
                              "Selected right-shift forecast does not match reconstructed candidate")
                        check(near(selected_span, right_span, EPS) and near(selected_cost, right_cost, EPS),
                              "Selected right-shift forecast metrics mismatch")
                        reason, graph_ok, shift_ok = "right_shift_selected", None, right_cost <= BUDGET + 1e-6
                        delta_span = delta_cost = None
                    else:
                        check(method in GRAPH_METHODS, "Shift-only baseline cannot select graph")
                        graph_ok = selected_cost <= BUDGET + 1e-6
                        shift_ok = right_cost <= BUDGET + 1e-6
                        if method == "shift19":
                            try:
                                reason, graph_ok, shift_ok = graph_choice_reason(
                                    selected_span, selected_cost, right_span, right_cost)
                            except ValueError as exc:
                                raise ValueError(
                                    f"{exc}; case={name} eval={seed} train={train} time={now} "
                                    f"method={method} graph=({selected_span},{selected_cost}) "
                                    f"shift=({right_span},{right_cost})") from exc
                        else:
                            reason = "graph_selected_without_shift_candidate"
                        delta_span, delta_cost = selected_span - right_span, selected_cost - right_cost
                    labels = event_type(case, now, previous_time, previous_failed, bool(failed))
                    record = dict(file_name=name, eval_seed=seed, train_seed=train, method=method,
                                  decision_index=j, time=now, next_event_time=stop,
                                  event_type=labels, visible_jobs=len(observed.release),
                                  visible_operations=nvis, frozen_operations=len(started),
                                  active_failure=int(failed), source=source,
                                  candidates=int(item_h["candidates"]),
                                  selected_predicted_makespan=selected_span,
                                  selected_predicted_cost=selected_cost,
                                  right_shift_predicted_makespan=right_span,
                                  right_shift_predicted_cost=right_cost,
                                  graph_minus_shift_predicted_makespan=delta_span,
                                  graph_minus_shift_predicted_cost=delta_cost,
                                  graph_choice_reason=reason,
                                  graph_forecast_within_budget=graph_ok,
                                  shift_forecast_within_budget=shift_ok,
                                  realised_starts_before_next_event=len(actual_prefix),
                                  right_shift_starts_before_next_event=len(right_prefix),
                                  same_execution_prefix=int(same),
                                  changed_operations=len(set(i for i, _, _ in actual_prefix)
                                                         ^ set(i for i, _, _ in right_prefix))
                                  + sum(1 for i, m, s in actual_prefix
                                        if i in {x for x, _, _ in right_prefix}
                                        and (m != next(x[1] for x in right_prefix if x[0] == i)
                                             or not near(s, next(x[2] for x in right_prefix if x[0] == i), EPS))),
                                  selected_only_operations=selected_only,
                                  right_shift_only_operations=shift_only,
                                  selected_planning_ms=float(item_h["decision_ms"]))
                    rows.append(record)
                    run_groups[key_run].append(record)
                    scenario_rows[(name, method)].append(record)
                    type_groups[(method, source, labels)].append(record)
                    previous_time, previous_failed = now, bool(item_h["failed"])

    check(len(rows) == p05_summary["decisions"], "Decision rows do not match P0-5 receipt")
    write_csv(output / "decision_diagnostic.csv", rows)

    run_rows = []
    for (method, name, seed, train), part in sorted(run_groups.items()):
        graph = [r for r in part if r["source"] == "graph"]
        run_rows.append(dict(file_name=name, eval_seed=seed, train_seed=train, method=method,
                             decisions=len(part), graph_selected=len(graph), shift_selected=len(part)-len(graph),
                             graph_selected_same_prefix_pct=(100*np.mean([r["same_execution_prefix"] for r in graph])
                                                              if graph else ""),
                             graph_forecast_makespan_delta=(np.mean([r["graph_minus_shift_predicted_makespan"] for r in graph])
                                                           if graph else ""),
                             graph_forecast_cost_delta=(np.mean([r["graph_minus_shift_predicted_cost"] for r in graph])
                                                        if graph else ""),
                             graph_selected_within_budget_pct=(100*np.mean([r["graph_forecast_within_budget"] for r in graph])
                                                               if graph else ""),
                             graph_selected_sole_budget_feasible_pct=(100*np.mean([r["graph_choice_reason"] == "graph_only_within_budget" for r in graph
                                                                                 if r["method"] == "shift19"])
                                                                      if graph and method == "shift19" else ""),
                             graph_changed_operations_per_decision=(np.mean([r["changed_operations"] for r in graph])
                                                                    if graph else "")))
    write_csv(output / "run_summary.csv", run_rows)

    summary_rows = []
    for method in METHODS:
        part = [r for r in rows if r["method"] == method]
        graph = [r for r in part if r["source"] == "graph"]
        summary_rows.append(dict(method=method, decisions=len(part), graph_selected=len(graph),
                                 shift_selected=len(part)-len(graph),
                                 graph_selection_pct=(100*len(graph)/len(part) if part else 0),
                                 graph_prefix_same_n=sum(r["same_execution_prefix"] for r in graph),
                                 graph_prefix_same_pct=(100*np.mean([r["same_execution_prefix"] for r in graph])
                                                        if graph else ""),
                                 graph_forecast_makespan_delta_mean=(np.mean([r["graph_minus_shift_predicted_makespan"] for r in graph])
                                                                     if graph else ""),
                                 graph_forecast_cost_delta_mean=(np.mean([r["graph_minus_shift_predicted_cost"] for r in graph])
                                                                 if graph else ""),
                                 graph_selected_within_budget_n=sum(bool(r["graph_forecast_within_budget"]) for r in graph),
                                 graph_selected_within_budget_pct=(100*np.mean([r["graph_forecast_within_budget"] for r in graph])
                                                                   if graph else ""),
                                 graph_selected_sole_budget_feasible_n=(sum(r["graph_choice_reason"] == "graph_only_within_budget" for r in graph)
                                                                        if method == "shift19" else ""),
                                 mean_selected_planning_ms=np.mean([r["selected_planning_ms"] for r in part]),
                                 caveat="Conditional winner-vs-right-shift diagnostic; unselected graph candidates are not saved"))
    write_csv(output / "summary.csv", summary_rows)

    event_rows = []
    for (method, source, labels), part in sorted(type_groups.items()):
        event_rows.append(dict(method=method, selected_source=source, event_type=labels,
                               decisions=len(part), base_instances=len({r["file_name"] for r in part}),
                               same_prefix_n=sum(r["same_execution_prefix"] for r in part),
                               same_prefix_pct=100*np.mean([r["same_execution_prefix"] for r in part]),
                               mean_visible_operations=np.mean([r["visible_operations"] for r in part]),
                               mean_frozen_operations=np.mean([r["frozen_operations"] for r in part]),
                               mean_planning_ms=np.mean([r["selected_planning_ms"] for r in part])))
    write_csv(output / "event_summary.csv", event_rows)

    per_instance = []
    for (name, method), part in sorted(scenario_rows.items()):
        graph = [r for r in part if r["source"] == "graph"]
        vals = {
            "graph_selected_same_prefix_pct": 100*np.mean([r["same_execution_prefix"] for r in graph]) if graph else math.nan,
            "graph_forecast_makespan_delta": np.mean([r["graph_minus_shift_predicted_makespan"] for r in graph]) if graph else math.nan,
            "graph_forecast_cost_delta": np.mean([r["graph_minus_shift_predicted_cost"] for r in graph]) if graph else math.nan,
            "graph_selected_within_budget_pct": 100*np.mean([r["graph_forecast_within_budget"] for r in graph]) if graph else math.nan,
            "graph_changed_operations_per_decision": np.mean([r["changed_operations"] for r in graph]) if graph else math.nan,
        }
        # The row is instance-level: average the three event seeds and all three training seeds.
        per_instance.append(dict(file_name=name, method=method,
                                 **{k:float(v) for k,v in vals.items()}))
    check(len({r["file_name"] for r in per_instance}) == 100
          and all(sum(x["method"] == m for x in per_instance) == 100 for m in GRAPH_METHODS),
          "Missing method-instance summaries")
    write_csv(output / "instance_summary.csv", per_instance)
    bootstrap_tables([dict(file_name=r["file_name"], method=r["method"], metric=k, value=r[k])
                      for r in per_instance for k in SUMMARY_METRICS], output)

    definitions = {
        "analysis": "Online execution-alignment diagnosis; no training or policy replay.",
        "comparison": "Saved selected candidate versus a right-shift candidate reconstructed at the same visible state.",
        "candidate_pool_boundary": "shift19 uses 19 graph candidates plus right-shift; main20 uses 20 graph candidates and has no right-shift candidate. Its graph-versus-shift comparison is post hoc, not a winner-selection rule.",
        "execution_prefix": "Starts of currently visible operations in [decision time, next logged decision time); these starts are committed before the next replan.",
        "independent_unit": "100 base instances; scenario seeds and training seeds are averaged within each base instance.",
        "bootstrap": {"seed": BOOT_SEED, "resamples": BOOT_N, "cluster": "base instance", "interval": "pointwise percentile 95% CI"},
        "not_claimed": ["unselected graph-candidate rankings", "full winner forecast calibration", "causal counterfactual production outcomes"],
        "input_lock": lock,
        "p05_summary": p05_summary,
        "outputs": ["decision_diagnostic.csv", "run_summary.csv", "summary.csv", "event_summary.csv", "instance_summary.csv", "cluster_bootstrap.csv"],
    }
    dump(output / "README.json", definitions)
    manifest = {"input": str(INPUT / "formal"), "p05_lock": lock,
                "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(output.iterdir()) if p.is_file() and p.name != "PASS.json"},
                "decisions": len(rows), "method_decisions": {m: sum(r["method"] == m for r in rows) for m in METHODS}}
    dump(output / "PASS.json", manifest)
    print("PASS P0-6A", json.dumps({"output": str(output), "decisions": len(rows),
                                    "methods": manifest["method_decisions"]}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="New output directory; existing paths are never overwritten")
    args = parser.parse_args()
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    check(output == ROOT or ROOT in output.parents, "Output directory must remain inside the project")
    if output.exists():
        raise SystemExit("Output exists; choose a new directory: " + str(output))
    output.mkdir(parents=True)
    try:
        run_diagnostic(output)
    except Exception:
        # Keep partial output for inspection; never delete or overwrite user data.
        raise


if __name__ == "__main__":
    main()
