"""Local IJPR supplement: pooled online evaluation, then isolated timing."""
import argparse
import fcntl
import multiprocessing as mp
import os
import platform
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
import torch

from ijpr_analysis import (ROOT, BUDGET, BOOT_N, BOOT_SEED, check, digest,
                           dump, read_csv)
from p05.run import INPUT, OUTPUT, load, settings
from run_ijpr import files_in, publish, sha256, verify_stage
from .analysis import factorial, online, reference_bridge
from .online import init_worker, worker
from .stats import cube, report
from .timing import benchmark

RUNS = ROOT/"ijpr_runs"
P06 = RUNS/"p06b_prefix_k5_formal_01"


def protocol():
    print("Checking inputs, old results and checkpoints ...",flush=True)
    old = load(OUTPUT/"protocol.json")
    check(digest(old)==digest(settings()),"P05 code, inputs or runtime changed")
    base = RUNS/"mac_01"
    sources = {}
    for folder, lock in [(base/s,digest(load(base/"protocol.json")))
                         for s in ("archive","dev","test")]+[
                         (OUTPUT/s,digest(old)) for s in ("smoke","formal")]:
        verify_stage(folder,lock)
        sources[str(folder.relative_to(ROOT))] = sha256(folder/"PASS.json")
    p6 = load(P06/"protocol.json")
    key = p6.pop("lock")
    check(digest(p6)==key, "P06B protocol changed")
    receipt = load(P06/"PASS.json")
    check(receipt["lock"]==key and receipt["files"]["analysis/results.csv"]==
          sha256(P06/"analysis/results.csv"),"P06B results changed")
    sources["p06b_analysis"] = receipt["files"]["analysis/results.csv"]
    return dict(inputs=sources, old_lock=digest(old), stages=old["stages"],budget=BUDGET,
                device="cpu",threads=1,python=platform.python_version(),numpy=np.__version__,
                scipy=scipy.__version__,torch=str(torch.__version__),platform=platform.platform(),
                code={p.name:sha256(p) for p in sorted(Path(__file__).parent.iterdir())
                      if p.suffix in (".py",".sh")},
                p07a="Reused data; main minus reward-only under BF minus same under MF.",
                p07b="P05 rolling protocol: reward-only full context, same draws and references.",
                p07c="Known END only for active repairs vs 2-unit estimate. Same clock rule. "
                     "Ex-post fixed-pool reference re-scoring is separate, not online.",
                p04="Serial after workers exit. 10 spaced cases, first eval, middle train; "
                    "three repeats, warmup excluded. Planner excludes validation after decide; "
                    "simulation excludes checkpoint and initial plan construction.",
                inference="Exploratory. Cluster by instance, average scenarios and training runs. "
                          "Pointwise 95% percentile intervals. Two-sided asymptotic signed ranks "
                          "(Pratt zeros; round paired differences to 10 decimals), Holm per contrasts.csv. "
                          "Signed ranks concern symmetric location, not means. Hit deltas in pp. "
                          "Smoke for implementation only, 100 draws.",
                bootstrap=[BOOT_SEED,BOOT_N])


def audit_second_set(folder, smoke):
    rows = read_csv(P06/"analysis/results.csv")
    spec = load(P06/"protocol.json")
    names = sorted({r["file_name"] for r in rows})
    seeds, trains = spec["evaluation_seeds"], spec["training_seeds"]
    check(len(names)==100 and len(rows)==3000,"Bad P06B grid")
    data = cube(rows,("shift","main20","full19","prefix19"),names,seeds,trains,("shift",))
    return report(folder,data,{a+"_minus_"+b:data[a]-data[b] for a,b in
                  [("full19","shift"),("full19","main20"),("prefix19","full19"),
                   ("prefix19","shift")]},names,seeds,trains,smoke)


def jobs_for(path, lock, stage, spec):
    n, _, seeds, trains = spec
    for seed in seeds:
        for i in range(n):
            yield (path,lock,stage,seed,i,0,"exact","shift")
            for t in trains:
                for m in ("main20","shift19"):
                    for arm in ("reward_only","exact"):
                        yield (path,lock,stage,seed,i,t,arm,m)


def run(folder, stage, cfg, workers):
    spec, lock = cfg["stages"][stage],digest(cfg)
    target = folder/stage
    if (target/"PASS.json").exists():
        print("PASS verified",stage,verify_stage(target,lock))
        return
    (target/"runs").mkdir(parents=True,exist_ok=True)
    jobs = list(jobs_for(target/"runs",lock,stage,spec))
    smoke = stage=="smoke"
    with TemporaryDirectory(dir=target,prefix=".partial-") as tmp:
        out = Path(tmp)
        print(stage,"P0-7B/C tasks",len(jobs),"workers",workers,flush=True)
        with mp.get_context("spawn").Pool(workers,initializer=init_worker) as pool:
            results = pool.imap_unordered(worker,jobs)
            summary = factorial(out/"p07a",smoke)
            summary["p04_tests"] = audit_second_set(out/"p04_robustness",smoke)
            summary["rescored_rows"] = reference_bridge(out/"reference_bridge",stage,spec)
            print("PASS replay analysis and reference checks",flush=True)
            for j,_ in enumerate(results,1):
                if j==1 or j%10==0 or j==len(jobs):
                    print(stage,"online",j,"/",len(jobs),flush=True)
            pool.close()
            pool.join()
        check(len(list((target/"runs").glob("*.json")))==len(jobs),"Unexpected run count")
        summary.update(online(out,stage,spec,jobs,lock))
        print("PASS P0-7B/C",summary,flush=True)
        summary["timed_runs"] = benchmark(target,out/"p04_serial",stage,spec,lock)
        publish(out,target/"analysis")
    with TemporaryDirectory(dir=target,prefix=".partial-") as tmp:
        marker = Path(tmp)/"PASS.json"
        dump(marker,dict(lock=lock,summary=summary,files=files_in(target)))
        marker.rename(target/"PASS.json")
    print("PASS",stage,verify_stage(target,lock),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["smoke","formal","all","status","verify"])
    action = ap.parse_args().action
    name = os.environ.get("P07_ID","p07_01")
    check(re.fullmatch("p07_[A-Za-z0-9_-]+",name),"Bad output name")
    folder = RUNS/name
    if action=="status":
        for s, count, timings in [("smoke",20,5),("formal",3900,150)]:
            path = folder/s
            print(s, "PASS receipt present" if (path/"PASS.json").exists() else "pending",
                  f"online={len(list(path.glob('runs/*.json')))}/{count}",
                  f"timing={len(list(path.glob('timing_runs/*.json')))}/{timings}")
        return
    workers = int(os.environ.get("P07_WORKERS","4"))
    check(1<=workers<=8,"P07_WORKERS must be 1..8")
    init_worker()
    if action=="verify":
        cfg = protocol()
        check(digest(load(folder/"protocol.json"))==digest(cfg),"Changed protocol")
        for s in ("smoke","formal"):
            print("PASS",s,verify_stage(folder/s,digest(cfg)))
        print("PASS P0-7 verified",folder)
        return
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".lock").open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running; use bash p07/run.sh status")
        cfg = protocol()
        path = folder/"protocol.json"
        if not path.exists():
            check(action!="formal","Start with all or smoke")
            with TemporaryDirectory(dir=folder) as tmp:
                f = Path(tmp)/"protocol.json"
                dump(f,cfg)
                f.rename(path)
        check(digest(cfg)==digest(load(path)),"Changed inputs/code. Use a new P07_ID.")
        if action in ("all","smoke"):
            run(folder,"smoke",cfg,workers)
        if action in ("all","formal"):
            verify_stage(folder/"smoke",digest(cfg))
            run(folder,"formal",cfg,workers)
            print("PASS P0-7A P0-7B P0-7C P0-4",folder)


if __name__=="__main__":
    main()
