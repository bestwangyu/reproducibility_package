# CPU workflow: archived evidence and new runs

Run all commands from the package root. Use **separate fresh copies** for restoring the historical outputs and for running new simulations. Both workflows use `ijpr_runs/`. A fresh run writes a protocol tied to its source, inputs and environment.

## 1. Inspect the evidence without installing PyTorch

```bash
python3 -B scripts/verify_release.py --restore
python3 -B scripts/analyze_p0s_cluster_robustness.py --save-dir ijpr_runs/frozen_test --output-dir outputs/frozen
```

Restoration refuses to overwrite an existing `ijpr_runs/`. The second command recomputes 18 original independent-test comparisons over 100 instance clusters with 10,000 bootstrap draws. Compare with `results/p0s_cluster_robustness/`. In the original main-policy aggregate, makespan = 116.2381, stability cost = 1.4892 and budget hits = 91.78%. A rate is stored as a fraction in the historical aggregate and in percent in the CPU summaries.

## 2. CPU environment

The archived CPU study used CPython 3.12.10 on macOS (Intel). The launchers require Bash and POSIX file locking. Use a compatible PyTorch wheel for the platform. Keep this environment separate from the older training environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ijpr.txt
export PYTHON_BIN=python
export DEVICE=cpu
export MPLBACKEND=Agg
python -B -m unittest discover -s tests
```

Set `PYTHON_BIN` in each new shell so the historical launchers use the active interpreter. The CPU entry points include a minimal Gym compatibility layer for the operations they use.

## 3. Recompute statistics or plot from the archived evidence

In the restored copy with the CPU environment active:

```bash
python -B scripts/reanalyze_major6_instance_clusters.py --output-dir outputs/paired
python -B scripts/plot_ijpr_v2.py --outdir outputs/figures
```

The first command needs only the packaged observation table, NumPy and SciPy. Compare with `results/statistics/major6_instance_cluster_final/`: 80 base instances, eight comparisons across three outcomes and Holm correction across 24 tests. The plotting script draws the training-effect and online paired-difference plots. The output stems retain the historical development numbering; identify figures by content. Fonts can differ across systems.

## 4. Generate new CPU results

Start with the environment in section 2 in a fresh copy **without** restored outputs. Keep the default run names, and stop at the first failing command. The smoke step first analyses 43,200 development and 18,000 test candidates. It then generates 36 new candidates on four instances. Expect 36 feasible schedules and zero release violations. The formal commands perform substantial additional computation.

```bash
export PYTHON_BIN=python
export DEVICE=cpu
export RUN_ID=mac_01
export P07_ID=p07_01
bash run_ijpr.sh smoke
bash run_ijpr.sh formal
bash confirmation/run.sh both smoke
bash confirmation/run.sh both formal
bash p05/run.sh smoke
bash p05/run.sh formal
bash p06a/run.sh ijpr_runs/p06a_online_diagnostic_04
bash p06b/run.sh smoke
bash p06b/run.sh formal
bash p07/run.sh all
bash p07/run.sh verify
```

The verification command on the last line is for a **new run in its own environment**. It compares the local platform and dependency versions against the freshly recorded protocol. Use the distribution verifier in section 1 for portable checks of the supplied evidence. Do not compare file hashes between new simulations and historical runs: execution times, machine paths, platform metadata and sampled trajectories may differ.

Optional exploratory repair and fixed-count comparisons, after `run_ijpr.sh formal`:

```bash
bash fallback/run.sh prepare
bash fallback/run.sh formal
bash fair20/run.sh prepare
bash fair20/run.sh formal
```

## 5. Read the experimental stages

| Folder under ijpr_runs | Interpretation |
| --- | --- |
| frozen_test | Per-cell selected results and disturbance scenarios from the original independent test |
| mac_01/archive | Selection on archived pools, including the original independent test |
| mac_01/dev and mac_01/test | CPU replay; test reuses 100 previously evaluated instances (main: 116.3857, 1.4999, 89.56%). Do not replace the frozen test with this estimate. |
| fallback_01 and fair20_01 | Exploratory comparisons of fallback and fixed-count selection on reused instances |
| confirmation_01 | Rule and graph comparisons with shared new cases and events; p02 and p03 use the same cases |
| p05_online_01 | Online decisions using the confirmation cases; 20 graph draws or 19 graph draws plus a right-shift candidate per graph-based decision |
| p06a_online_diagnostic_04 | Choice and execution-prefix comparisons: 14,733 hybrid decisions, 7,051 graph selections, 2,092 changed prefixes |
| p06b_prefix_k5_formal_01 | Second generated set; 100 instances, 3,000 runs, including a short-horizon selection variant |
| p07_01/formal/analysis | Selector by training comparisons (p07a), online controls (p07b), repair information (p07c), reference re-scoring and timing |

The online right-shift baseline yielded 146.5579, 0.4696 and 99.67%; the hybrid yielded 146.4370, 1.1318 and 89.44%, respectively. Report makespan, stability cost and budget-hit rate jointly. Online feasibility and compliance with the realised budget are separate outcomes. Timing is hardware-specific.
