# Schedule stability in dynamic flexible job shops

**Reproducibility package v1.1.0 · Software author: Yu Wang**

Study: *Schedule stability in dynamic flexible job shops: evaluating graph reinforcement learning from scenario replay to online rescheduling*.

This package provides the frozen graph policies, benchmark instances, experiment code and results used to study the trade-off between makespan and changes to a published production plan. The scenarios include job arrivals, machine failures and repairs. Policy training uses a fixed stability-cost weight. At inference, the selector screens feasible candidates against a stability budget, with a fallback if the budget is missed. The budget is not a guarantee on the realised schedule.

## Start here

From the repository root, use Python 3.12 to check the package offline. No GPU or external Python packages are needed for the integrity check.

```bash
python3 -B scripts/verify_release.py
```

The final line should read `PASS release v1.1.0`. The check verifies file hashes, original instance and checkpoint manifests, experimental receipts and selected numerical results. It does not retrain policies or rerun the study.

- [Inspect archived results, run the CPU experiments or reproduce the statistics](IJPR_RUN.md)
- [Original training and frozen-checkpoint evaluations](protocol/REPRODUCTION.md)
- [Experimental protocols and provenance](protocol/README.md)
- [Changes in this release](RELEASE_NOTES.md)

## Which results to compare

| Question | Where to look |
| --- | --- |
| How did the frozen policy perform on the original independent test? | `results/independent_test/aggregate.csv`; clustered comparisons in `results/p0s_cluster_robustness/` |
| How did training and selection affect the same candidate pools? | `archived_pools/`, `mac_01/archive/analysis/`, `p07_01/formal/analysis/p07a/` |
| How did policies compare with rules and repairs on fresh instances? | `confirmation_01/compare/formal/analysis/` |
| What happened when only the current shop state was available at each decision? | `p05_online_01/formal/analysis/`, `p06a_online_diagnostic_04/`, `p07_01/formal/analysis/p07b/` |
| How sensitive were the results to repair information and the planning horizon? | `p07_01/formal/analysis/p07c/`, `p06b_prefix_k5_formal_01/analysis/` |

Run paths above are relative to `ijpr_runs/` after restoration. The source ZIPs are under `evidence/`. In scenario replay the selector compares complete trajectories. In online rescheduling it chooses at each decision epoch and only the actions taken before the next event are executed. The two protocols answer different questions. Later reuse of the original test instances is exploratory; it does not constitute another independent test.

## Citation and rights

Use [CITATION.cff](CITATION.cff) for this software version. The [v1.0.1 DOI](https://doi.org/10.5281/zenodo.23083696) identifies the earlier version only. For this release cite the v1.1.0 record or the [repository](https://github.com/bestwangyu/reproducibility_package) and tag.

Author-owned code and checkpoints: Apache-2.0. Original results and protocol documentation: CC BY 4.0. See [license scope](LICENSE_SCOPE.md), [data and checkpoint terms](DATA_AND_CHECKPOINTS_NOTICE.md), [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md). This work extends [fjsp-drl](https://github.com/songwenas12/fjsp-drl) by Song et al. ([article](https://doi.org/10.1109/TII.2022.3189725)). Retain the original attributions and applicable terms.
