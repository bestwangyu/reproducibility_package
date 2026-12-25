"""Create publication figures from locked results without changing the protocol."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"ijpr_runs/p07_01/formal/analysis"
SEED = 20260901
B = 10000


def rows(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, prefix):
    fig.savefig(prefix.with_suffix(".pdf"),bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"),dpi=600,bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".tiff"),dpi=600,bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".svg"),bbox_inches="tight")
    plt.close(fig)


def figure12(out):
    source=SRC/"p07a/dev/contrasts.csv"
    data=rows(source)
    order=["training_BF","training_MF"]
    labels=["Budget-first","Makespan-first"]
    columns=[
        ("makespan","Makespan\n(time units)",(-3.5,.5)),
        ("stability_cost","Stability cost\n(normalized units)",(-.5,.1)),
        ("hit_pct","Budget-hit rate\n(percentage points)",(-3,40)),
    ]
    colors=["#147D83","#C56A2D"]
    fig,axes=plt.subplots(1,3,figsize=(7.0,2.91),sharey=True)
    for ax,(metric,title,xlim) in zip(axes,columns,strict=True):
        for y,(key,label,color) in enumerate(zip(order,labels,colors,strict=True)):
            row=next(r for r in data if r["contrast"]==key and r["metric"]==metric)
            mean=float(row["delta"]); lo=float(row["ci025"]); hi=float(row["ci975"])
            ax.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt="o",markersize=5.3,
                        color=color,ecolor=color,elinewidth=1.5,capsize=3,zorder=3)
        ax.axvline(0,color="#333333",lw=.85,ls=(0,(3,2)),zorder=1)
        ax.set_xlim(*xlim); ax.set_yticks([0,1])
        if ax is axes[0]:
            ax.set_yticklabels(labels)
        else:
            ax.tick_params(labelleft=False)
        ax.set_ylim(1.38,-.38); ax.set_title(title,fontsize=8.2,pad=8)
        ax.grid(axis="x",color="#D9DEE2",lw=.55); ax.set_axisbelow(True)
        ax.tick_params(axis="both",labelsize=7.6,length=2.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.suptitle("Cost-trained minus reward-only",y=1.12,fontsize=9,fontweight="bold")
    fig.subplots_adjust(left=.245,right=.99,bottom=.17,top=.87,wspace=.38)
    save(fig,out/"fig12_training_effect_by_selector")


def arrays():
    replay=rows(SRC/"p07b/results.csv")
    repair=rows(SRC/"p07c/results.csv")
    metrics=("makespan","stability_cost","hit_pct")
    replay_methods=("shift","main20","shift19","reward_only_main20","reward_only_shift19")
    grouped=defaultdict(lambda:defaultdict(list))
    for row in replay:
        if row["method"] in replay_methods:
            grouped[row["method"]][row["file_name"]].append([float(row[k]) for k in metrics])
    for row in repair:
        method=row["method"]
        if method in ("shift","main20","shift19"):
            # P07C repeats the P07B arms as paired controls; verify, then skip.
            matches=[x for x in replay if x["file_name"]==row["file_name"]
                     and x["eval_seed"]==row["eval_seed"]
                     and x["train_seed"]==row["train_seed"] and x["method"]==method]
            assert len(matches)==1
            assert all(abs(float(row[k])-float(matches[0][k]))<=1e-10 for k in metrics)
        elif method in ("exact_shift","exact_main20","exact_shift19"):
            grouped[method][row["file_name"]].append([float(row[k]) for k in metrics])
    names=sorted(grouped["shift"])
    methods=["shift","exact_shift","main20","shift19","reward_only_main20","reward_only_shift19",
             "exact_main20","exact_shift19"]
    data={}
    for method in methods:
        assert sorted(grouped[method])==names,(method,len(grouped[method]))
        assert len(names)==100
        assert all(len(grouped[method][n])==(3 if method in ("shift","exact_shift") else 9) for n in names)
        data[method]=np.array([np.mean(grouped[method][name],axis=0) for name in names])
    np.testing.assert_allclose(data["exact_shift"],data["shift"],rtol=0,atol=1e-10)
    return names,methods,data


def effect_stats(d, idx):
    boot=d[idx].mean(axis=1)
    return d.mean(axis=0),np.percentile(boot,[2.5,97.5],axis=0)


def figure13(out):
    names,methods,data=arrays()
    baseline=data["shift"]
    display=[
        ("main20","Graph-20, cost-trained","#147D83","o"),
        ("shift19","19+1, cost-trained","#147D83","s"),
        ("reward_only_main20","Graph-20, reward-only","#C56A2D","o"),
        ("reward_only_shift19","19+1, reward-only","#C56A2D","s"),
        ("exact_main20","Graph-20, repair end known","#547A4A","^"),
        ("exact_shift19","19+1, repair end known","#547A4A","D"),
    ]
    panels=[
        (0,"Makespan difference",(-32,5)),
        (1,"Stability-cost difference",(-.15,3.3)),
        (2,"Budget-hit difference",(-105,10)),
    ]
    fig,axes=plt.subplots(1,3,figsize=(7.0,3.66),sharey=True)
    # This RNG is used only to bootstrap paired instance-level differences.
    draws=np.random.default_rng(SEED).integers(len(names),size=(B,len(names)))
    effects={k:effect_stats(data[k]-baseline,draws) for k,*_ in display}
    for file, key, contrast in [
            ("p07b","shift19","hybrid_minus_shift"),
            ("p07b","reward_only_shift19","reward_hybrid_minus_shift"),
            ("p07c","exact_shift19","exact_hybrid_minus_shift")]:
        mean,ci=effects[key]
        tests={r["metric"]:r for r in rows(SRC/file/"contrasts.csv") if r["contrast"]==contrast}
        for j,m in enumerate(("makespan","stability_cost","hit_pct")):
            np.testing.assert_allclose([mean[j],*ci[:,j]],
                [float(tests[m][k]) for k in ("delta","ci025","ci975")],rtol=0,atol=1e-9)
    labels=[v[1] for v in display]
    for pi,(ax,(idx,title,xlim)) in enumerate(zip(axes,panels,strict=True)):
        for y,(key,label,color,marker) in enumerate(display):
            mean,ci=effects[key]
            lo,hi=ci[:,idx]
            ax.errorbar(mean[idx],y,xerr=[[mean[idx]-lo],[hi-mean[idx]]],
                        fmt=marker,markersize=4.8,color=color,ecolor=color,
                        elinewidth=1.25,capsize=2.2,zorder=3)
        ax.axvline(0,color="#30343B",lw=.9,ls=(0,(3,2)))
        ax.set_xlim(*xlim); ax.set_title(f"{chr(97+pi)}  {title}",loc="left",fontsize=8.1,pad=6)
        ax.set_yticks(range(len(labels)))
        if pi==0:
            ax.set_yticklabels(labels,fontsize=7.3)
        else:
            ax.tick_params(labelleft=False)
        ax.set_ylim(len(labels)-.6,-.4); ax.grid(axis="x",color="#D9DEE2",lw=.55); ax.set_axisbelow(True)
        ax.tick_params(axis="x",labelsize=7.3,length=2.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_xlabel("Time units",fontsize=7.5)
    axes[1].set_xlabel("Normalized units",fontsize=7.5)
    axes[2].set_xlabel("Percentage points",fontsize=7.5)
    fig.subplots_adjust(left=.255,right=.99,bottom=.12,top=.95,wspace=.38)
    save(fig,out/"fig13_online_paired_differences")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--outdir",type=Path,required=True)
    args=parser.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({"font.family":"Arial","font.size":8,
                         "axes.linewidth":.75,"pdf.fonttype":42,
                         "svg.fonttype":"none","legend.frameon":False})
    figure12(args.outdir)
    figure13(args.outdir)
    print("PASS figures",args.outdir)


if __name__=="__main__":
    main()
