"""Replay factorial, reference-only re-scoring and paired online comparisons."""
import gzip
import json
from collections import defaultdict

from ijpr_analysis import (ROOT, EVAL, TRAIN_SEEDS, METRICS, BUDGET, candidate, choose,
                           check, read_csv, write_csv, digest)
from ijpr_repair import validate
from p05.run import INPUT, load
from .online import archived, audit, context, traces
from .stats import cube, report


def factorial(folder, smoke):
    root = ROOT/"ijpr_runs/mac_01"
    for label, source, n in [("archive_dev", root/"archive/analysis/dev", 80),
                             ("dev", root/"dev/analysis", 80),
                             ("test_reuse", root/"test/analysis", 100)]:
        rows = []
        for row in read_csv(source/"selections.csv"):
            if row["model"] not in ("main","reward_only") or float(row["budget"]) != BUDGET:
                continue
            check(int(row["pool_size"]) == 20, "Wrong replay pool size")
            rows.append(dict(row, method=row["model"]+"_"+row["selector"]))
        names = sorted({r["file_name"] for r in rows})
        check(len(names) == n and len(rows) == n*36, "Wrong factorial grid")
        data = cube(rows, ("main_BF","main_MF","reward_only_BF","reward_only_MF"),
                    names, EVAL, TRAIN_SEEDS)
        bf = data["main_BF"] - data["reward_only_BF"]
        mf = data["main_MF"] - data["reward_only_MF"]
        tests = {"training_x_selection_BF_minus_MF": bf-mf, "training_BF":bf,
                 "training_MF":mf, "BF_minus_MF_main":data["main_BF"]-data["main_MF"],
                 "BF_minus_MF_reward":data["reward_only_BF"]-data["reward_only_MF"]}
        report(folder/label, data, tests, names, EVAL, TRAIN_SEEDS, smoke)
        print("P0-7A", label, "instances", n, "interaction", (bf-mf).mean(axis=(0,1,2)))
    return {"splits":3, "tests_per_split":20}


def reference_bridge(folder, stage, spec):
    """Re-evaluate identical fixed replay pools, no online performance claim."""
    n, _, seeds, trains = spec
    rows, names = [], []
    for seed in seeds:
        base = INPUT/"p03"/stage/f"eval_{seed}"
        cases = {}
        for i, entry in enumerate(traces(stage,seed)):
            name, world, _ = context(stage,seed,i)
            ref = archived(stage,seed,i,"shift",0)["reference"]
            cases[name] = world, entry["reference"], ref
        check(len(cases) == n, "Missing replay traces")
        if not names:
            names = sorted(cases)
        check(sorted(cases)==names, "Replay instance mismatch")

        def pools(model, train, k):
            result = defaultdict(list)
            with gzip.open(base/f"{model}_{train}/plans.jsonl.gz","rt") as f:
                for line in f:
                    obj = json.loads(line)
                    name = obj["file_name"]
                    world, old, new = cases[name]
                    span, cost = validate(world, obj["schedule"], old)
                    check(abs(span-obj["makespan"])<=5e-5 and abs(cost-obj["stability_cost"])<=1e-5,
                          "Replay objectives differ")
                    updated = validate(world, obj["schedule"], new)[1]
                    result[name].append((obj["repeat"], span, cost, updated))
            for name in names:
                result[name].sort()
                check([v[0] for v in result[name]]==list(range(k)), "Partial replay pool")
            return result

        repairs = pools("reroute",0,2)
        for t in trains:
            graph = pools("main",t,20)
            for name in names:
                for label, pool in [("main20",graph[name]),
                                    ("shift19",graph[name][:19]+repairs[name][:1]),
                                    ("shift",repairs[name][:1])]:
                    if label == "shift" and t != trains[0]:
                        continue
                    train = 0 if label == "shift" else t
                    def score(index):
                        return [candidate(name,seed,label,train,i,v[1],v[index])
                                for i,v in enumerate(pool)]
                    old, new = score(2), score(3)
                    a, b = choose(old,"BF",BUDGET), choose(new,"BF",BUDGET)
                    fixed = choose([new[a["repeat"]]],"BF",BUDGET)
                    for mode, best in [("original",a),("fixed_winner",fixed),("reranked",b)]:
                        rows.append(dict(file_name=name,eval_seed=seed,train_seed=train,
                                         method=label+"_"+mode, winner=best["repeat"],
                                         **{k:best[k] for k in METRICS}))
    methods = sorted({r["method"] for r in rows})
    data = cube(rows,methods,names,seeds,trains,[m for m in methods if m.startswith("shift_")])
    tests = {}
    for m in ("shift19","main20","shift"):
        tests[m+"_score_only"] = data[m+"_fixed_winner"]-data[m+"_original"]
        if m!="shift":
            tests[m+"_reranking"] = data[m+"_reranked"]-data[m+"_fixed_winner"]
    report(folder,data,tests,names,seeds,trains,stage=="smoke")
    write_csv(folder/"rescored.csv",rows)
    return len(rows)


def online(folder, stage, spec, jobs, lock):
    n, _, seeds, trains = spec
    rows = []
    names = sorted(e["file_name"] for e in traces(stage,seeds[0]))
    check(len(set(names))==n,"Wrong number of online instances")
    def record(name, seed, t, m, info):
        rows.append(dict(file_name=name, eval_seed=seed, train_seed=t, method=m,
                         decisions=info["decisions"], candidates=info["candidates"],
                         **{k:info[k] for k in METRICS}))
    for seed in seeds:
        for i in range(n):
            name, world, _ = context(stage,seed,i)
            ref = archived(stage,seed,i,"shift",0)["reference"]
            for m,t in [("shift",0)]+[(m,t) for t in trains for m in ("main20","shift19")]:
                info = archived(stage,seed,i,m,t)
                audit(info,world,ref,m)
                record(name,seed,t,m,info)
    for data_dir, _, _, seed, i, t, arm, method in jobs:
        name = traces(stage,seed)[i]["file_name"]
        payload = load(data_dir/f"{seed}_{i:03d}_{arm}_{method}_{t}.json")
        check(digest(payload["result"])==payload["checksum"] and
              payload["key"]==digest([lock,stage,name,seed,i,t,arm,method]), "Changed record")
        record(name,seed,t,arm+"_"+method,payload["result"])
    def write(label, methods, single, comparisons):
        dest = folder/label
        data = cube(rows,methods,names,seeds,trains,single)
        tests = {k:sum(data[l]-data[r] for l,r in pairs) for k,pairs in comparisons.items()}
        report(dest,data,tests,names,seeds,trains,stage=="smoke")
        subset = [r for r in rows if r["method"] in methods]
        write_csv(dest/"results.csv",subset)
        return len(subset)
    b = write("p07b",("shift","main20","shift19","reward_only_main20","reward_only_shift19"),
              ("shift",),{"training_graph":[("main20","reward_only_main20")],
                          "training_hybrid":[("shift19","reward_only_shift19")],
                          "training_x_pool":[("shift19","reward_only_shift19"),
                                             ("reward_only_main20","main20")],
                          "hybrid_minus_shift":[("shift19","shift")],
                          "reward_hybrid_minus_shift":[("reward_only_shift19","shift")]})
    c = write("p07c",("shift","main20","shift19","exact_shift","exact_main20","exact_shift19"),
              ("shift","exact_shift"),{
                  "exact_minus_estimated_"+m:[("exact_"+m,m)] for m in ("shift","main20","shift19")
              } | {"exact_hybrid_minus_shift":[("exact_shift19","exact_shift")],
                   "repair_info_x_method":[("exact_shift19","exact_shift"),("shift","shift19")]})
    return dict(p07b_rows=b,p07c_rows=c,new_runs=len(jobs),feasible=len(rows),release_violations=0)
