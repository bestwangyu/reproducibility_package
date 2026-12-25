"""P0-6B short-horizon selector, with a fresh locked confirmation set."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import platform
import random
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dynamic.arrivals import JobArrivalGenerator
from dynamic.breakdowns import MachineBreakdownGenerator
from evaluate_constrained_pilot import load_policy
from ijpr_analysis import ROOT, BUDGET, BOOT_SEED, BOOT_N, check, digest, dump, write_csv
from ijpr_repair import read_case, validate
from p05.events import initial
from p06b.events import simulate
from run_ijpr import sha256, verify_stage
from train_constrained_dynamic import setup_seed
from verify_reproduction_inputs import TRAIN_SEEDS, verify_inputs


SOURCE = ROOT / "ijpr_runs/p05_online_01"
SMOKE = (4, 20330606, (20330660,), TRAIN_SEEDS[:1])
FORMAL = (100, 20330602, (20330710, 20330810, 20330910), TRAIN_SEEDS)
METHODS = ("shift", "main20", "full19", "prefix19")
METRICS = ("makespan", "stability_cost", "hit_pct", "excess")
OUTPUTS = ROOT / "ijpr_runs"


def load(path):
    return json.loads(path.read_text())


def case_signature(lines):
    return digest([list(map(int, line.split())) for line in lines[1:] if line.strip()])


def existing_signatures(exclude_folder=None):
    signatures = set()
    manifest = ROOT / "protocol/instance_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = ROOT / row["package_path"]
            signatures.add(case_signature(path.read_text().splitlines()))
    for pattern in ("confirmation_*/**/instances/*.fjs", "p06b_*/instances/*.fjs"):
        for path in (ROOT / "ijpr_runs").glob(pattern):
            if exclude_folder is None or exclude_folder not in path.parents:
                signatures.add(case_signature(path.read_text().splitlines()))
    return signatures


def make_instances(folder, count, seed):
    """Generate a new base set and reject overlap with archived/generated cases."""
    from env.case_generator import CaseGenerator

    folder.mkdir(parents=True, exist_ok=True)
    setup_seed(seed)
    previous = existing_signatures(folder.resolve())
    generator = CaseGenerator(10, 5, 4, 6, flag_same_opes=False)
    records = []
    for i in range(count):
        lines = generator.get_case(i)[0]
        signature = case_signature(lines)
        check(signature not in previous, "Duplicate/overlapping instance detected")
        previous.add(signature)
        path = folder / f"p06b_{seed}_{i:03d}.fjs"
        payload = "".join(lines)
        if path.exists():
            check(path.read_text() == payload, "Existing generated case differs: " + path.name)
        else:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(payload)
        records.append(dict(file_name=path.name, sha256=sha256(path), signature=signature))
    return [folder / r["file_name"] for r in records], records


def settings(stage, output, records):
    p05_protocol = load(SOURCE / "protocol.json")
    verify_stage(SOURCE / "formal", digest(p05_protocol))
    check(p05_protocol["inputs"] == verify_inputs(), "Frozen P0-5 input archive changed")
    for name, expected in p05_protocol["code"].items():
        check(sha256(ROOT / "p05" / name) == expected, "Locked P0-5 source changed: " + name)
    n, case_seed, eval_seeds, trains = SMOKE if stage == "smoke" else FORMAL
    code_paths = sorted((ROOT / "p06b").glob("*.py"))
    dependencies = {"p05/events.py": sha256(ROOT / "p05/events.py"),
                    "p05/planner.py": sha256(ROOT / "p05/planner.py"),
                    "ijpr_repair.py": sha256(ROOT / "ijpr_repair.py"),
                    "ijpr_analysis.py": sha256(ROOT / "ijpr_analysis.py")}
    return dict(task="P0-6B", stage=stage, case_count=n, case_seed=case_seed,
                evaluation_seeds=list(eval_seeds), training_seeds=list(trains),
                instance_manifest=records, instance_nonoverlap=True,
                method_names=list(METHODS), primary_method="prefix19",
                candidate_pool="19 sampled graph candidates + 1 right-shift candidate",
                prefix_k=5, budget=BUDGET,
                rule="Keep candidates passing full-visible-schedule feasibility and stability checks. "
                     "If any candidate meets B, minimise H5, then full stability cost, then full makespan. "
                     "If none meets B, minimise full stability cost, then H5, then full makespan. "
                     "H5 is max completion time minus now over the first five not-yet-started visible "
                     "operations sorted by candidate start time and operation index.",
                no_future_information="No next external-event timestamp, unreleased job, actual repair end, or future calendar is passed to candidate scoring.",
                source_p05=digest(p05_protocol),
                p05_receipt_sha256=sha256(SOURCE / "formal/PASS.json"),
                input_manifest=verify_inputs(),
                checkpoints={str(p): sha256(ROOT / p) for p in [
                    "checkpoints/base/reference_save_10_5.pt",
                    *[f"checkpoints/main/main_seed_{t}.pt" for t in trains]]},
                code={p.name: sha256(p) for p in code_paths},
                dependencies=dependencies, device="cpu", python=platform.python_version(),
                numpy=np.__version__, torch=str(torch.__version__),
                bootstrap=[BOOT_SEED, BOOT_N],
                archive_dir=str(output))


def make_scenarios(paths, seed):
    arrivals = JobArrivalGenerator(seed, 8.).generate_batch(
        len(paths), 10, 6, id_prefix=f"p06b-arrival-{seed}")
    failures = MachineBreakdownGenerator(seed+1, 8., 2.).generate_batch(
        len(paths), 5, 1, id_prefix=f"p06b-breakdown-{seed}")
    return arrivals, failures


def save_once(path, key, create):
    if not path.exists():
        result = create()
        payload = dict(key=key, result=result, checksum=digest(result))
        with TemporaryDirectory(dir=path.parent, prefix=".partial-") as tmp:
            temp = Path(tmp) / "run.json"
            dump(temp, payload)
            temp.rename(path)
    saved = load(path)
    check(saved["key"] == key and digest(saved["result"]) == saved["checksum"],
          "Saved run checksum/key mismatch: " + str(path))
    return saved["result"]


def verify_output(path, lock):
    marker = load(path / "PASS.json")
    files = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*"))
             if p.is_file() and p.name != "PASS.json" and not any(
                 x.startswith(".partial-") for x in p.relative_to(path).parts)}
    check(marker["lock"] == lock and marker["files"] == files,
          "Completed P0-6B output changed/incomplete")
    return marker["summary"]


def aggregate(rows, names, stage, folder):
    n, _, eval_seeds, trains = SMOKE if stage == "smoke" else FORMAL
    check(len(names) == n, "Wrong base-instance count")
    summary = []
    per_method = {}
    for method in METHODS:
        part = [r for r in rows if r["method"] == method]
        repeats = [0] if method == "shift" else list(trains)
        grid = {(r["file_name"], int(r["eval_seed"]), int(r["train_seed"])) for r in part}
        expected = {(name, seed, train) for name in names for seed in eval_seeds for train in repeats}
        check(grid == expected and len(part) == len(expected), "Incomplete paired grid: " + method)
        summary.append(dict(method=method, instances=n, rows=len(part),
                            misses=sum(float(r["hit_pct"]) == 0 for r in part),
                            mean_decisions=mean(r["decisions"] for r in part),
                            mean_decision_ms=mean(r["decision_ms"] for r in part),
                            **{k: mean(float(r[k]) for r in part) for k in METRICS}))
        by_name = {name: [] for name in names}
        for r in part:
            by_name[r["file_name"]].append([float(r[k]) for k in METRICS])
        per_method[method] = np.array([np.mean(by_name[name], axis=0) for name in names])

    rng = np.random.default_rng(BOOT_SEED)
    draw = rng.integers(n, size=(BOOT_N if stage == "formal" else 50, n))
    contrasts = []
    for right in ("full19", "main20", "shift"):
        delta = per_method["prefix19"] - per_method[right]
        lower, upper = np.percentile(delta[draw].mean(axis=1), [2.5, 97.5], axis=0)
        for j, metric in enumerate(METRICS):
            contrasts.append(dict(left="prefix19", right=right, metric=metric,
                                  n_instances=n, delta=delta[:, j].mean(),
                                  ci025=lower[j], ci975=upper[j],
                                  resamples=len(draw), seed=BOOT_SEED))
    write_csv(folder / "results.csv", rows)
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "contrasts.csv", contrasts)
    return summary


def execute(stage, output, config, protocol, lock, paths, manifest):
    if (output / "PASS.json").exists():
        return verify_output(output, lock)
    n, case_seed, eval_seeds, trains = SMOKE if stage == "smoke" else FORMAL
    check(manifest == protocol["instance_manifest"], "Generated instance manifest differs from protocol")
    legacy = load_policy(config, torch.device("cpu"), ROOT / "checkpoints/base/reference_save_10_5.pt", 0)
    policies = {t: load_policy(config, torch.device("cpu"),
                               ROOT / f"checkpoints/main/main_seed_{t}.pt", 3) for t in trains}
    rows = []
    total = n * len(eval_seeds) * (1 + 3*len(trains))
    for seed in eval_seeds:
        arrivals, failures = make_scenarios(paths, seed)
        case_records = []
        for path, arrival, failure in zip(paths, arrivals, failures, strict=True):
            case_records.append(read_case(path, arrival, failure))
        base = output / f"eval_{seed}"
        base.mkdir(exist_ok=True)
        scenario_file = base / "scenarios_and_references.json"
        traces = []
        for path, arrival, failure, case in zip(paths, arrivals, failures, case_records, strict=True):
            ref = initial(legacy, case)
            traces.append(dict(file_name=path.name, arrival=arrival.to_dict(),
                               breakdown=failure.to_dict(), reference=ref,
                               instance_sha256=sha256(path)))
        if scenario_file.exists():
            check(digest(load(scenario_file)) == digest(traces), "Scenario/reference file changed")
        else:
            dump(scenario_file, traces)
        for i, (path, case, trace) in enumerate(zip(paths, case_records, traces, strict=True)):
            ref = trace["reference"]
            for method, train in [("shift", 0)] + [
                    (m, t) for t in trains for m in ("main20", "full19", "prefix19")]:
                key = digest([lock, path.name, seed, method, train, trace["instance_sha256"]])
                run_path = base / f"{i:03d}_{method}_{train}.json"
                if method == "shift":
                    policy = None
                else:
                    policy = policies[train]
                result = save_once(run_path, key,
                                   lambda: simulate(case, ref, policy, method, [seed, i, train]))
                span, cost = validate(case, result["schedule"], result["reference"])
                check((span, cost) == (result["makespan"], result["stability_cost"]),
                      "Run result metric mismatch")
                rows.append(dict(file_name=path.name, eval_seed=seed, train_seed=train,
                                 **{k: v for k, v in result.items()
                                    if k not in ("schedule", "reference", "history")}))
                print(f"{stage} {len(rows)}/{total} eval={seed} case={i} train={train} method={method}", flush=True)
    analysis = output / "analysis"
    analysis.mkdir(exist_ok=True)
    summary = aggregate(rows, [p.name for p in paths], stage, analysis)
    receipt = dict(instances=n, scenarios=n*len(eval_seeds), runs=len(rows),
                   feasible=len(rows), release_violations=0,
                   decisions=sum(int(r["decisions"]) for r in rows), summary=summary)
    files = {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*"))
             if p.is_file() and p.name != "PASS.json" and not any(
                 x.startswith(".partial-") for x in p.relative_to(output).parts)}
    dump(output / "PASS.json", dict(lock=lock, summary=receipt, files=files))
    return verify_output(output, lock)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "formal", "status"))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    check(ROOT in output.parents, "Output directory must remain under project root")
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "status":
        print("PASS" if (output / "PASS.json").exists() else "INCOMPLETE",
              output, load(output / "PASS.json") if (output / "PASS.json").exists() else "")
        return
    if (output / "PASS.json").exists():
        print("PASS P0-6B", verify_output(output, load(output / "protocol.json")["lock"]))
        return
    with (output / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("P0-6B run already active; inspect its log/status")
        n, case_seed, eval_seeds, trains = SMOKE if args.stage == "smoke" else FORMAL
        instance_dir = output / "instances"
        paths, records = make_instances(instance_dir, n, case_seed)
        protocol = settings(args.stage, output, records)
        lock = digest(protocol)
        protocol["lock"] = lock
        protocol_path = output / "protocol.json"
        if protocol_path.exists():
            old = load(protocol_path)
            old_lock = old.pop("lock", None)
            check(old_lock == digest(old) == lock, "Protocol/code changed; use a new output directory")
        else:
            dump(protocol_path, protocol)
        config = load(ROOT / "config.json")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        summary = execute(args.stage, output, config, protocol, lock, paths, records)
        print("PASS P0-6B", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
