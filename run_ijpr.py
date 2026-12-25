"""Run the IJPR extension, keeping archived results and new experiments separate."""
import argparse
import fcntl
import json
import platform
import uuid

import numpy as np

from ijpr_analysis import (BUDGET, BOOT_N, BOOT_SEED, EVAL, K, THRESHOLDS, PREFIX, ROOT,
                           TRAIN_SEEDS, archived_cell, check, digest, dump, read_csv,
                           report, scenarios, select, write_csv)
from ijpr_repair import failure_only_check
from verify_reproduction_inputs import sha256, verify_inputs


def manifest():
    paths = [p for pattern in ("*.py", "config.json", "env/*.py", "graph/*.py", "utils/*.py",
                               "dynamic/*.py", "protocol/*manifest.csv", "protocol/independent_test_v1.json",
                               "archived_pools/*/*.csv", "archived_pools/*/*.json", "run_ijpr.sh")
             for p in ROOT.glob(pattern)]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)}


def offline(split, folder):
    names = [p.name for p in scenarios(split, EVAL[0])[0]]
    models = list(PREFIX) if split == "dev" else ["main"]
    records = [r for model in models for train in TRAIN_SEEDS for seed in EVAL
               for r in archived_cell(split, model, train, seed)]
    folder.mkdir()
    selected = select(records, K, split == "dev")
    stats = report(folder, selected, EVAL, names, models, TRAIN_SEEDS, BOOT_N)
    print(f"PASS archive {split}: candidates={len(records)} selections={len(selected)}")
    for row in stats:
        print("{method}: {makespan:.4f} / {stability_cost:.4f} / {hit_pct:.2f}%".format(**row))
    return len(records)


def restore(folder, fingerprint):
    receipt = json.loads((folder / "complete.json").read_text())
    check(receipt["fingerprint"] == fingerprint, "Cell mismatch " + str(folder))
    for name in ("timing.json", "plans.jsonl.gz", "candidates.csv"):
        check(receipt["files"][name] == sha256(folder / name), "Changed cell " + str(folder))
    rows = read_csv(folder / "candidates.csv")
    for row in rows:
        for key in ("eval_seed", "train_seed", "repeat"):
            row[key] = int(row[key])
        for key in ("makespan", "stability_cost"):
            row[key] = float(row[key])
    return rows, json.loads((folder / "timing.json").read_text())


def run_or_resume(folder, fingerprint, args):
    from ijpr_experiment import run_cell
    if folder.exists():
        print("Verified cell reuse:", folder)
        return restore(folder, fingerprint)
    temp = folder.with_name(".partial-" + uuid.uuid4().hex)
    rows, timing = run_cell(temp, *args)
    dump(temp / "complete.json", dict(fingerprint=fingerprint, files={
        f: sha256(temp / f) for f in ("candidates.csv", "plans.jsonl.gz", "timing.json")}))
    temp.rename(folder)
    return rows, timing


def fresh(stage, folder, device, lock):
    from ijpr_experiment import make_reference
    smoke = stage == "smoke"
    split = "test" if stage == "test" else "dev"
    count = 4 if smoke else (80 if split == "dev" else 100)
    k = 2 if smoke else K
    seeds = EVAL[:1] if smoke else EVAL
    trains = TRAIN_SEEDS[:1] if smoke else TRAIN_SEEDS
    cfg = json.loads((ROOT / "config.json").read_text())
    batches = [("shift", 0, 1), ("reroute", 0, k)]
    batches.extend((m, t, k) for m in PREFIX for t in trains)
    records, times = [], []
    for seed in seeds:
        directory = folder / f"eval_{seed}"
        directory.mkdir(exist_ok=True)
        tmp = folder / (".partial-" + uuid.uuid4().hex)
        tmp.mkdir()
        print(f"{stage} reference eval={seed} n={count}", flush=True)
        context = make_reference(split, seed, count, cfg, device, tmp)
        names = [p.name for p in context[0]]
        ref_path = directory / "scenarios_and_references.json"
        temp_ref = tmp / ref_path.name
        ref_hash = sha256(temp_ref)
        if ref_path.exists():
            check(sha256(ref_path) == ref_hash, "Regenerated reference differs, use another run ID")
        else:
            temp_ref.rename(ref_path)
        for model, train, repeats in batches:
            cell = directory / f"{model}_{train}"
            key = digest([lock, stage, seed, model, train, repeats, ref_hash])
            rows, timing = run_or_resume(cell, key, (model, train, seed, repeats, context, cfg, device))
            records.extend(rows)
            times.append(timing)
            print(f"PASS cell={cell.name} eval={seed} candidates={len(rows)}", flush=True)
    check(len(records) == count * len(seeds) * sum(i[2] for i in batches), "Candidate count mismatch")
    chosen = select(records, k, split == "dev")
    stats = folder / (".partial-" + uuid.uuid4().hex)
    stats.mkdir()
    write_csv(stats / "timing.csv", times)
    report(stats, chosen, seeds, names, list(PREFIX)+["shift", "reroute"], trains,
           100 if smoke else BOOT_N)
    publish(stats, folder / "analysis")
    return dict(cells=len(times), candidates=len(records), selections=len(chosen),
                feasible=sum(t["feasible"] for t in times), release_violations=0)


def publish(src, dest):
    if not dest.exists():
        src.rename(dest)
    else:
        for item in src.iterdir():
            check(sha256(item) == sha256(dest / item.name), "Existing output differs: " + str(dest))


def files_in(path):
    return {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*"))
            if p.is_file() and p.name != ".DS_Store"
            and not any(s.startswith(".partial-") for s in p.relative_to(path).parts)
            and p != path / "PASS.json"}


def verify_stage(path, lock):
    receipt = json.loads((path / "PASS.json").read_text())
    check(receipt["lock"] == lock and receipt["files"] == files_in(path),
          "Incomplete or changed output: " + str(path))
    return receipt["summary"]


def execute(stage, root, lock, device):
    path = root / stage
    path.mkdir(exist_ok=True)
    if (path / "PASS.json").exists():
        summary = verify_stage(path, lock)
    else:
        if stage == "archive":
            tmp = path / (".partial-" + uuid.uuid4().hex)
            tmp.mkdir()
            summary = {split: offline(split, tmp / split) for split in ("dev", "test")}
            publish(tmp, path / "analysis")
        else:
            summary = fresh(stage, path, device, lock)
        receipt = dict(summary=summary, files=files_in(path), lock=lock)
        temp = path / (".partial-" + uuid.uuid4().hex)
        dump(temp, receipt)
        temp.rename(path / "PASS.json")
    print(f"PASS {stage}: {summary}", flush=True)


def pack(root, lock):
    import tarfile
    for stage in ("archive", "smoke", "dev", "test"):
        verify_stage(root / stage, lock)
    target = root.parent / (root.name + "_return.tar.gz")
    temporary = root.parent / (".partial-" + uuid.uuid4().hex)
    with tarfile.open(temporary, "w:gz", compresslevel=5) as tar:
        for f in sorted(root.rglob("*")):
            if f.is_file() and not any(s.startswith(".partial-") for s in f.parts):
                tar.add(f, arcname=str(f.relative_to(root.parent)))
    checksum = sha256(temporary)
    temporary.replace(target)
    target.with_name(target.name + ".sha256").write_text(checksum + "  " + target.name + "\n")
    print("PASS bundle:", target, checksum)


def status(root):
    plan = root / "protocol.json"
    if not plan.exists():
        print("No run yet. Start with: bash run_ijpr.sh smoke")
        return
    lock = digest(json.loads(plan.read_text()))
    print("Results:", root)
    for stage in ("archive", "smoke", "dev", "test"):
        path = root / stage
        if (path / "PASS.json").exists():
            print(f"PASS {stage}: {verify_stage(path, lock)}")
        elif path.exists():
            cells = len(list(path.glob("eval_*/[a-z]*/complete.json")))
            print(f"{stage}: {cells}/{5 if stage == 'smoke' else 33} cells saved"
                  if stage != "archive" else "archive: pending verification")
        else:
            print(f"{stage}: not started")


def main():
    import re
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "dev", "test", "pack", "formal", "status"])
    parser.add_argument("--run", default="mac_01")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = parser.parse_args()
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run), "Unsafe run name")
    root = ROOT / "ijpr_runs" / args.run
    if args.stage == "status":
        return status(root)
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{args.run} already active. Use: bash run_ijpr.sh status")
        run(args, root)


def run(args, root):
    import torch
    from train_constrained_dynamic import configure_device, select_device
    device = select_device(args.device)
    torch.set_num_threads(1)
    if device.type == "cuda":
        configure_device(device)
    print("Checking archive, scenario and software identity ...")
    inputs = verify_inputs()
    print("PASS frozen inputs:", inputs)
    config = dict(version="ijpr-dfjsp-v1", base="1.0.1", inputs=inputs,
                  device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                  python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
                  numpy=np.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  training=list(TRAIN_SEEDS), evaluation=list(EVAL), repeats=K,
                  nominal_budget=BUDGET, dev_thresholds=list(THRESHOLDS), boot_seed=BOOT_SEED,
                  resamples=BOOT_N, failure_only_check=failure_only_check(),
                  scenario=dict(initial_jobs=6, mean_interarrival=8, mtbf=8, repair=2, failures=1),
                  sha256=manifest())
    lock = digest(config)
    plan = root / "protocol.json"
    if plan.exists():
        check(digest(json.loads(plan.read_text())) == lock, "Code/environment changed: use a new RUN_ID")
    else:
        dump(plan, config)
    if args.stage == "smoke":
        execute("archive", root, lock, device)
        execute("smoke", root, lock, device)
        return
    for prereq in ["archive", "smoke"]:
        verify_stage(root / prereq, lock)
    if args.stage in ("dev", "formal"):
        execute("dev", root, lock, device)
    if args.stage in ("test", "formal"):
        verify_stage(root / "dev", lock)
        execute("test", root, lock, device)
    if args.stage == "pack":
        pack(root, lock)
    elif args.stage in ("formal", "test"):
        verify_stage(root / "test", lock)
        print("PASS local:", root)


if __name__ == "__main__":
    main()
