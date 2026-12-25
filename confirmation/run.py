"""Independent workers with identical deterministic inputs; combine only after verification."""
import argparse
import fcntl
import gzip
import json
import platform
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ijpr_analysis import (BUDGET, ROOT, candidate, check, digest, dump, grouped, read_csv, write_csv)
from ijpr_repair import validate
from run_ijpr import (files_in, manifest, publish, restore, run_or_resume, sha256,
                      verify_inputs, verify_stage)
from .design import STAGES, METHODS, PAIRS, analyse, instance_inputs, reference, select
from .rules import RULES, SOURCE, dispatch

OUT = ROOT/"ijpr_runs/confirmation_01"
CROSS = [(name, ref) for name in ("shift19", "pooled18_2")
         for ref in METHODS["p02"]]
LOCAL = {"p02": [("rules7_shift", "rules7"), ("rules7_repairs", "rules7_shift")],
         "p03": PAIRS, "compare": CROSS}


def protocol():
    import torch
    old = json.loads((ROOT/"ijpr_runs/mac_01/protocol.json").read_text())
    check(manifest() == old["sha256"], "Base code differs from frozen mac_01")
    return dict(inputs=verify_inputs(), base=digest(old), budget=BUDGET, stages=STAGES,
                design="New 10x5 generated cases, 4-6 operations per job; six initial jobs, "
                       "mean interarrival 8; one failure per machine, MTBF 8, mean repair 2. "
                       "No-failure reference. Scenario replay, not online. Paired instance bootstrap; "
                       "pointwise intervals. Parallel timings are diagnostic only.",
                primary="shift19 minus pooled18_2, makespan; also report cost and budget hits",
                source=SOURCE, methods=METHODS, comparisons=LOCAL, python=platform.python_version(),
                torch=str(torch.__version__), numpy=np.__version__, device="cpu",
                code={p.name:sha256(p) for p in sorted(Path(__file__).parent.glob("*"))
                      if p.suffix in (".py",".sh")})


def rule_cell(folder, key, rule, seed, ctx):
    if folder.exists():
        return restore(folder,key)
    paths, _, _, cases, _, refs = ctx
    with TemporaryDirectory(dir=folder.parent, prefix=".partial-") as tmp:
        temp = Path(tmp)
        records = []
        with gzip.open(temp/"plans.jsonl.gz","xt") as stream:
            for p, case, ref in zip(paths, cases, refs, strict=True):
                schedule = dispatch(case, rule)
                span, cost = validate(case, schedule, ref)
                r = candidate(p.name, seed, rule, 0, 0, span, cost)
                records.append(r)
                stream.write(json.dumps(dict(r, schedule=schedule), allow_nan=False)+"\n")
        write_csv(temp/"candidates.csv", records)
        report = dict(model=rule, train_seed=0, eval_seed=seed, batch_size=len(paths),
                      repeats=1,candidates=len(paths),feasible=len(paths),release_violations=0)
        dump(temp/"timing.json", report)
        dump(temp/"complete.json", dict(fingerprint=key, files=files_in(temp)))
        temp.rename(folder)
        return records,report


def execute(task, stage, folder, lock):
    import torch
    n, _, seeds, trains = STAGES[stage]
    cfg = json.loads((ROOT/"config.json").read_text())
    device = torch.device("cpu")
    paths = instance_inputs(stage, folder/"instances")
    batches = [("reroute",0,2)]
    if task == "p02":
        batches.extend((m,0,1) for m in RULES)
    else:
        batches.extend(("main",t,20) for t in trains)
    rows, audits = [], []
    for seed in seeds:
        sub = folder / f"eval_{seed}"
        sub.mkdir(exist_ok=True)
        trace = sub/"scenarios_and_references.json"
        print(f"{task}: reference seed={seed} n={n}", flush=True)
        with TemporaryDirectory(dir=sub,prefix=".partial-") as tmp:
            tmptrace = Path(tmp)/trace.name
            ctx = reference(paths, seed, cfg, device, tmptrace)
            if trace.exists():
                check(sha256(trace)==sha256(tmptrace), "Reference mismatch")
            else:
                tmptrace.rename(trace)
        pools = {}
        for model,train,k in batches:
            cell = sub/f"{model}_{train}"
            key = digest([lock,stage,task,seed,model,train,k,sha256(trace)])
            if model in RULES:
                records,report = rule_cell(cell,key,model,seed,ctx)
            else:
                records,report = run_or_resume(cell,key,(model,train,seed,k,ctx,cfg,device))
            pools[model,train] = grouped(records, ("file_name",))
            check(len(records)==n*k==report["feasible"]==report["candidates"]
                  and not report["release_violations"], "Cell failed validation")
            check(all(r["model"]==model and r["train_seed"]==train and r["eval_seed"]==seed
                      for r in records), "Cell metadata mismatch")
            for path in paths:
                check([r["repeat"] for r in pools[model,train][path.name,]]==list(range(k)),
                      "Truncated or misordered candidate stream")
            audits.append({a:report[a] for a in ("model","train_seed","eval_seed","repeats",
                                                "candidates","feasible","release_violations")})
            print(f"PASS {task} cell {len(audits)}/{len(seeds)*len(batches)} {cell.name}")
        for path in paths:
            rows.extend(select(task,path.name,seed,pools,trains))
    with TemporaryDirectory(dir=folder,prefix=".partial-") as tmp:
        out = Path(tmp)
        write_csv(out/"selections.csv", rows)
        write_csv(out/"cells.csv", audits)
        analyse(out,rows,METHODS[task],LOCAL[task],stage)
        publish(out,folder/"analysis")
    return dict(cells=len(audits),candidates=sum(a["candidates"] for a in audits),
                feasible=sum(a["feasible"] for a in audits),release_violations=0,selections=len(rows))


def combine(stage, folder, lock):
    a, b = [OUT/task/stage for task in METHODS]
    for sub in (a,b):
        verify_stage(sub, lock)
    check(files_in(a/"instances")==files_in(b/"instances"), "Different cases")
    for seed in STAGES[stage][2]:
        for filename in ("scenarios_and_references.json", "reroute_0/candidates.csv"):
            item = f"eval_{seed}/{filename}"
            check(sha256(a/item)==sha256(b/item), "Inputs/repair differ: "+item)
    rows = read_csv(a/"analysis/selections.csv")+read_csv(b/"analysis/selections.csv")
    with TemporaryDirectory(dir=folder,prefix=".partial-") as tmp:
        analyse(Path(tmp),rows,METHODS["p02"]+METHODS["p03"],CROSS,stage)
        publish(Path(tmp),folder/"analysis")
    return dict(matched_scenarios=STAGES[stage][0]*len(STAGES[stage][2]), comparisons=len(CROSS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=["p02","p03","compare","status"])
    parser.add_argument("stage",choices=STAGES,nargs="?",default="formal")
    args = parser.parse_args()
    task,stage = args.task,args.stage
    path = OUT/"protocol.json"
    if task=="status":
        if not path.exists():
            print("Not started")
            return
        lock = digest(json.loads(path.read_text()))
        for key in LOCAL:
            for label in STAGES:
                folder = OUT/key/label
                if (folder/"PASS.json").exists():
                    print("PASS", key,label,verify_stage(folder,lock))
                else:
                    print(key,label, "saved cells:",len(list(folder.glob("eval_*/*/complete.json"))))
        return
    import torch
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".protocol.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        settings = protocol()
        lock = digest(settings)
        if not path.exists():
            check(stage=="smoke","Run smoke first")
            pending = OUT/(".partial-"+uuid.uuid4().hex)
            dump(pending,settings)
            pending.rename(path)
        check(digest(json.loads(path.read_text()))==lock,"Changed inputs/code; keep previous runs separate")
    with (OUT/(task+".lock")).open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(task+" already running")
        if stage=="formal":
            verify_stage(OUT/task/"smoke", lock)
        folder = OUT/task/stage
        folder.mkdir(parents=True,exist_ok=True)
        receipt = folder/"PASS.json"
        if not receipt.exists():
            summary = combine(stage,folder,lock) if task=="compare" else execute(task,stage,folder,lock)
            pending = folder/(".partial-"+uuid.uuid4().hex)
            dump(pending,dict(summary=summary,files=files_in(folder),lock=lock))
            pending.rename(receipt)
        print("PASS", task,stage,verify_stage(folder,lock))


if __name__=="__main__":
    main()
