"""Online P0-5. Never pass an archived reference, a future job, or a calendar to the planner."""
import argparse
import fcntl
import json
import platform
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dynamic.arrivals import JobArrivalScenario
from dynamic.breakdowns import MachineBreakdownScenario
from evaluate_constrained_pilot import load_policy
from ijpr_analysis import (ROOT, BUDGET, BOOT_SEED, BOOT_N, METRICS, check, digest,
                           dump, write_csv)
from ijpr_repair import read_case, validate
from run_ijpr import files_in, verify_stage, verify_inputs, sha256, manifest, publish
from .events import initial, simulate, REPAIR_ESTIMATE

INPUT = ROOT/"ijpr_runs/confirmation_01"
OUTPUT = ROOT/"ijpr_runs/p05_online_01"
TASKS = ("shift", "main20", "shift19")
PAIRS = [("shift19","main20"), ("shift19","shift")]


def load(path):
    return json.loads(path.read_text())


def settings():
    original = load(INPUT/"protocol.json")
    base = load(ROOT/"ijpr_runs/mac_01/protocol.json")
    check(manifest()==base["sha256"] and digest(base)==original["base"],"Frozen inputs changed")
    receipts = {}
    for stage in ("smoke","formal"):
        source = INPUT/"p03"/stage
        verify_stage(source,digest(original))
        receipts[stage] = sha256(source/"PASS.json")
    return dict(code={p.name:sha256(p) for p in Path(__file__).parent.iterdir()
                      if p.suffix in (".py",".sh")}, source=digest(original), receipts=receipts,
                inputs=verify_inputs(), stages=original["stages"], device="cpu",
                python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
                methods=TASKS, budget=BUDGET, repair_forecast=REPAIR_ESTIMATE,
                protocol="Same P03 cases and exogenous events; do not use archived references. "
                         "At t=0 greedy legacy HGNN; freeze published targets and insert arrivals "
                         "by earliest feasible gap finish. Replan remaining visible work on arrival, "
                         "failure, recovery and forecast expiry. No future releases or repair ends. "
                         "B=1.7 per visible operation, realised metrics on all jobs. "
                         "20 candidates per decision for graph policies, NOT per trajectory. "
                         "Policy probabilities with per-row normalisation; machine availability "
                         "uses forecast residual downtime. Main comparison shift19 vs main20. "
                         "Single-thread decision times exclude reference, event loop and IO.",
                bootstrap=[BOOT_SEED,BOOT_N], pairs=PAIRS)


def analyse(rows, folder, spec, stage):
    n, _, seeds, trains = spec["stages"][stage]
    names = sorted({r["file_name"] for r in rows})
    check(len(names)==n,"Wrong case count")
    tables, summaries, contrasts = {}, [], []
    write_csv(folder/"results.csv",rows)
    for m in TASKS:
        part = [r for r in rows if r["method"]==m]
        grid = {(r["file_name"],r["eval_seed"],r["train_seed"]):r for r in part}
        repeats = [0] if m=="shift" else trains
        check(len(part)==len(grid)==n*len(seeds)*len(repeats),"Broken grid")
        values = np.array([[[[grid[name,seed,t][k] for k in METRICS] for t in repeats]
                            for seed in seeds] for name in names])
        tables[m] = values.mean(axis=(1,2))
        summaries.append(dict(method=m,instances=n,rows=len(part),
                              misses=sum(r["hit_pct"]==0 for r in part),
                              mean_replans=mean(r["decisions"] for r in part),
                              mean_candidates_per_run=mean(r["candidates"] for r in part),
                              mean_planning_ms_per_run=mean(r["decision_ms"] for r in part),
                              **{k:mean(r[k] for r in part) for k in METRICS}))
    size = BOOT_N if stage=="formal" else 50
    idx = np.random.default_rng(BOOT_SEED).integers(n,size=(size,n))
    for left,right in PAIRS:
        d = tables[left]-tables[right]
        lo,hi = np.percentile(d[idx].mean(axis=1),[2.5,97.5],axis=0)
        for i,k in enumerate(METRICS):
            contrasts.append(dict(left=left,right=right,metric=k,instances=n,
                                  delta=d[:,i].mean(),ci025=lo[i],ci975=hi[i],resamples=size))
    write_csv(folder/"summary.csv",summaries)
    write_csv(folder/"contrasts.csv",contrasts)

def once(target, create, key):
    if not target.exists():
        record = create()
        with TemporaryDirectory(dir=target.parent,prefix=".partial-") as tmp:
            tmpfile = Path(tmp)/"result.json"
            dump(tmpfile,dict(key=key,result=record,checksum=digest(record)))
            tmpfile.rename(target)
    saved = load(target)
    check(saved["key"]==key and digest(saved["result"])==saved["checksum"],str(target))
    return saved["result"]


def run(stage, spec, lock):
    n, _, seeds, trains = spec["stages"][stage]
    target = OUTPUT/stage
    receipt = target/"PASS.json"
    if receipt.exists():
        return verify_stage(target,lock)
    target.mkdir(exist_ok=True)
    cfg = load(ROOT/"config.json")
    def model(relative, dim):
        return load_policy(cfg,torch.device("cpu"),ROOT/"checkpoints"/relative,dim)
    legacy = model("base/reference_save_10_5.pt",0)
    models = {t:model(f"main/main_seed_{t}.pt",3) for t in trains}
    source = INPUT/"p03"/stage
    rows = []
    total = n*len(seeds)*(1+2*len(trains))
    for seed in seeds:
        traces = load(source/f"eval_{seed}/scenarios_and_references.json")
        check(len(traces)==n,"Missing source traces")
        sub = target/f"eval_{seed}"
        sub.mkdir(exist_ok=True)
        for i,item in enumerate(traces):
            name = item["file_name"]
            case = read_case(source/"instances"/name,
                             JobArrivalScenario.from_dict(item["arrival"]),
                             MachineBreakdownScenario.from_dict(item["breakdown"]))
            ref = initial(legacy,case)
            published = None
            for m,t in [("shift",0)]+[(m,t) for t in trains for m in TASKS[1:]]:
                path = sub/f"{i:03d}_{m}_{t}.json"
                key = digest([lock,stage,name,seed,t,m])
                def compute():
                    return simulate(case,ref,models.get(t),m,[seed,i,t])
                info = once(path,compute,key)
                check(info["method"]==m and (published is None or published==info["reference"]),
                      "Different commitments")
                published = info["reference"]
                span,cost = validate(case,info["schedule"],published)
                check((span,cost)==(info["makespan"],info["stability_cost"]),"Metric mismatch")
                rows.append(dict(file_name=name,eval_seed=seed,train_seed=t,
                                 **{k:v for k,v in info.items()
                                    if k not in ("schedule","reference","history")}))
                print(f"{stage} {len(rows)}/{total} eval={seed} case={i} train={t} method={m}", flush=True)
    with TemporaryDirectory(dir=target,prefix=".partial-") as tmp:
        analyse(rows,Path(tmp),spec,stage)
        publish(Path(tmp),target/"analysis")
    summary = dict(instances=n,scenarios=n*len(seeds),runs=len(rows),feasible=len(rows),
                   release_violations=0,decisions=sum(x["decisions"] for x in rows))
    with TemporaryDirectory(dir=target,prefix=".partial-") as tmp:
        marker = Path(tmp)/"PASS.json"
        dump(marker,dict(lock=lock,summary=summary,files=files_in(target)))
        marker.rename(receipt)
    return verify_stage(target,lock)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["smoke","formal","status"])
    stage = parser.parse_args().stage
    path = OUTPUT/"protocol.json"
    if stage=="status":
        if not path.exists():
            print("Run smoke first")
            return
        spec = load(path)
        for name,(n,_,seeds,trains) in spec["stages"].items():
            folder = OUTPUT/name
            if (folder/"PASS.json").exists():
                print("PASS",name,verify_stage(folder,digest(spec)))
            else:
                count = len(list(folder.glob("eval_*/*.json")))
                print(name, f"{count}/{n*len(seeds)*(1+2*len(trains))} saved")
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/".lock").open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running: bash p05/run.sh status")
        print("Verifying frozen P03 inputs ...")
        spec = settings()
        lock = digest(spec)
        if not path.exists():
            check(stage=="smoke","Run smoke first")
            dump(path,spec)
        check(digest(load(path))==lock,"Changed code or inputs; preserve the existing run")
        if stage=="formal":
            verify_stage(OUTPUT/"smoke",lock)
        print("PASS",stage,run(stage,spec,lock))
        print("PASS P0-5",stage,OUTPUT)


if __name__=="__main__":
    main()
