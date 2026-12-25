"""Single-process, same-workload online planning benchmark; exclude I/O and loading."""
from time import perf_counter
import random

import numpy as np

from ijpr_analysis import check, digest, write_csv
from p05.events import simulate
from p05.run import load, once
from .online import archived, context, policy, signature


def benchmark(target, folder, stage, spec, lock):
    n, _, seeds, trains = spec
    seed, t = seeds[0], trains[len(trains)//2]
    smoke = stage=="smoke"
    cases = [0] if smoke else list(range(0,n,10))
    repetitions = 1 if smoke else 3
    variants = [("shift","shift",0), ("main","main20",t), ("main","shift19",t),
                ("reward_only","main20",t), ("reward_only","shift19",t)]
    directory = target/"timing_runs"
    directory.mkdir(exist_ok=True)
    cfg = {(model,m):None if model=="shift" else policy(model,train)
           for model,m,train in variants}
    timing, decisions = [], []
    def run(i, model, m, train):
        _, case, ref = context(stage,seed,i)
        start = perf_counter()
        info = simulate(case, ref, cfg[model,m], m, [seed,i,train])
        total_ms = (perf_counter()-start)*1000
        if model=="reward_only":
            old = load(target/"runs"/f"{seed}_{i:03d}_{model}_{m}_{train}.json")["result"]
        else:
            old = archived(stage,seed,i,m,train)
        check(signature(old)==signature(info),"Timing reproduced different schedule")
        return dict(total_ms=total_ms,planning_ms=info["decision_ms"],
                    decision_ms=[h["decision_ms"] for h in info["history"]],
                    schedule_signature=signature(info))
    print("P0-4 serial CPU timing: warmup excluded",flush=True)
    for model,m,train in variants:
        run(1,model,m,train)
    for rep in range(repetitions):
        for i in cases:
            methods = variants.copy()
            random.Random(20260901+rep*n+i).shuffle(methods)
            name = context(stage,seed,i)[0]
            for pos,(model,m,train) in enumerate(methods):
                label = m if model!="reward_only" else model+"_"+m
                path = directory/f"{rep}_{i:03d}_{label}.json"
                rec = once(path,lambda:run(i,model,m,train),
                           digest([lock,"serial",name,rep,pos,label]))
                ids = dict(method=label,file_name=name,eval_seed=seed,train_seed=train,
                           repetition=rep+1,order=pos+1)
                timing.append(dict(**ids,simulation_ms=rec["total_ms"],
                                   planning_ms=rec["planning_ms"],decisions=len(rec["decision_ms"])))
                decisions.extend(dict(**ids,decision=j+1,ms=ms)
                                 for j,ms in enumerate(rec["decision_ms"]))
            print("P0-4 serial",len(timing),"/",len(cases)*repetitions*5,flush=True)
    rows = []
    for m in sorted({r["method"] for r in timing}):
        runs = [r for r in timing if r["method"]==m]
        ms = [r["ms"] for r in decisions if r["method"]==m]
        rows.append(dict(method=m,cases=len(cases),runs=len(runs),decisions=len(ms),
                         mean_simulation_ms=np.mean([r["simulation_ms"] for r in runs]),
                         mean_planning_ms_per_run=np.mean([r["planning_ms"] for r in runs]),
                         mean_ms_per_decision=np.mean(ms),median_ms_per_decision=np.median(ms),
                         p95_ms_per_decision=np.percentile(ms,95)))
    folder.mkdir()
    write_csv(folder/"summary.csv", rows)
    write_csv(folder/"runs.csv",timing)
    write_csv(folder/"decisions.csv",decisions)
    return len(timing)
