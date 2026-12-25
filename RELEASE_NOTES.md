# v1.1.0 — Scenario replay and online rescheduling

This release extends the v1.0.1 frozen-checkpoint workflow (base commit `0f7f50e5dd20b528cb263bee7f17535b458fda50`). It includes:

- 36 historical candidate pools, rule and repair baselines, and selection comparisons.
- Paired experiments on newly generated instances, rolling online rescheduling, execution-prefix diagnostics and repair-information sensitivity analyses.
- Instance-level inference, serial timing summaries, tests, an offline verifier and a guide to regenerating results.

Version-specific software attribution is Yu Wang. Historical copyright and upstream attribution are retained. Prior versions remain separate: [v1.0.0](https://doi.org/10.5281/zenodo.23040391), [v1.0.1](https://doi.org/10.5281/zenodo.23083696).

## Provenance of the evidence

The eight indexed archives contain outputs covered by 22 completed-stage receipts and their protocols. Logs, caches, superseded retries and failed runs are excluded. A separate `frozen_test.zip` contains the necessary per-cell files for 21 original frozen-test cells. The distribution manifest covers all nine ZIPs. The earlier release checklist, staging instructions, placeholder statements and validation memo remain available in the v1.0.1 history.

Two machine-specific paths were made relative in the distributed copies. The P06A receipt's input field was shortened to the project-relative path. For P06B, the archive directory was part of the protocol hash. Changing that directory required regenerating the portable protocol lock, 3,000 task keys derived from it and the associated file hashes. This is a packaging transformation, not a new experiment. The original receipt is in `evidence/original_p06b_receipt.json`; `evidence/index.json` records the original and portable hashes. The verifier reverses the key substitution in memory and compares the task files against the historical hashes. The schedule payloads, metrics and analysis tables are unchanged.

The distribution preserves historical identifiers in run protocols and source files for traceability. They denote the execution environment and base version of those runs. Use `VERSION` for the package version.
