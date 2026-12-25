"""Paired base-instance inference. All comparisons are exploratory."""
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from ijpr_analysis import BOOT_N, BOOT_SEED, METRICS, check, write_csv


def holm(p):
    order = np.argsort(p)
    out = np.ones(len(order))
    out[order] = np.minimum(1, np.maximum.accumulate(
        np.asarray(p)[order] * np.arange(len(order), 0, -1)))
    return out


def cube(rows, methods, names, seeds, trains, single=()):
    """Keep scenario and training axes for sensitivity checks; never count them as n."""
    groups = defaultdict(dict)
    for row in rows:
        m = row["method"]
        if m not in methods:
            continue
        key = row["file_name"], int(row["eval_seed"]), int(row["train_seed"])
        check(key not in groups[m], f"Duplicate {m}: {key}")
        values = [float(row[k]) for k in METRICS]
        check(np.isfinite(values).all() and values[0] > 0 and min(values[1:]) >= 0
              and values[2] in (0, 100), f"Invalid {m}: {key}")
        groups[m][key] = values
    data = {}
    for m in methods:
        runs = (0,) if m in single else trains
        expected = {(f, s, t) for f in names for s in seeds for t in runs}
        check(groups[m].keys() == expected, f"Unpaired or missing rows: {m}")
        data[m] = np.array([[[groups[m][f, s, t] for t in runs]
                             for s in seeds] for f in names])
    return data


def report(folder, data, comparisons, names, seeds, trains, smoke=False):
    folder.mkdir(parents=True, exist_ok=True)
    n = len(names)
    size = 100 if smoke else BOOT_N
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(n, size=(size, n))
    summary, tests, blocks, per_instance = [], [], [], []
    for m, values in data.items():
        check(values.shape[:2] == (n, len(seeds)), "Wrong dimensions: " + m)
        summary.append(dict(method=m, instances=n, rows=values[..., 0].size,
                            **dict(zip(METRICS, values.mean(axis=(0, 1, 2))))))
    for label, delta in comparisons.items():
        d = delta.mean(axis=(1, 2))
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5], axis=0)
        for name, values in zip(names, d, strict=True):
            per_instance.append(dict(contrast=label, file_name=name,
                                     **dict(zip(METRICS, values))))
        for axis, keys, kind in [(1, seeds, "eval"), (2, trains, "train")]:
            if delta.shape[axis] != len(keys):
                continue
            for key, values in zip(keys, np.moveaxis(delta, axis, 0), strict=True):
                blocks.append(dict(contrast=label, block=kind, seed=key,
                                   **dict(zip(METRICS, values.mean(axis=(0, 1))))))
        for j, k in enumerate(METRICS):
            x = d[:, j]
            rounded = np.round(x, 10)
            sd = x.std(ddof=1)
            w, p = (0., 1.) if not np.any(rounded) else wilcoxon(
                rounded, zero_method="pratt", alternative="two-sided", method="asymptotic")
            tests.append(dict(contrast=label, metric=k, instances=n, delta=x.mean(),
                              ci025=lo[j], ci975=hi[j], dz=x.mean()/sd if sd else "",
                              positive=int(sum(rounded > 0)), negative=int(sum(rounded < 0)),
                              zero=int(sum(rounded == 0)), W=w, p_raw=p,
                              bootstrap_seed=BOOT_SEED, resamples=size))
    for row, adj in zip(tests, holm([r["p_raw"] for r in tests]), strict=True):
        row.update(holm_family_size=len(tests), p_holm=adj)
    for filename, table in [("summary", summary), ("contrasts", tests),
                            ("by_seed", blocks), ("paired_deltas", per_instance)]:
        write_csv(folder / (filename + ".csv"), table)
    return len(tests)
