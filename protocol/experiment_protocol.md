# Frozen experiment protocol

## Problem and environment

The task is a dynamic flexible job shop scheduling problem with job-release, operation-completion, machine-failure-start, and repair-completion events. A job is hidden from the graph state and action set until its release time. A failed or repairing machine cannot receive a new operation. If operation completion and failure start occur within `1e-5`, they are treated as simultaneous. Completion is recorded first, followed by repair completion, failure start, and job release updates; the next dispatch decision is generated only after the state update.

## Policy and inference

The graph policy is initialized from `checkpoints/base/reference_save_10_5.pt` and fine-tuned with a fixed stability-cost advantage. The main setting uses three training seeds and a fixed multiplier of 1.0 with multiplier learning rate 0.0. Inference generates 20 stochastic candidates. Candidates are first checked for scheduling feasibility, then screened by the stability budget, and finally ranked by makespan. If no feasible candidate satisfies the budget, the feasible candidate with the smallest stability cost is retained.

## Replay and online rescheduling

The frozen results and replay analyses compare completed candidate trajectories. The online experiment instead recomputes a plan from currently visible information at each decision and executes only its prefix up to the next event. The online hybrid pools 19 graph proposals with one right-shift plan. A predicted budget hit does not guarantee a realised hit. See [CPU workflow](../IJPR_RUN.md) for the separate analysis sets.

## Statistical unit

The original instance-by-scenario observations are retained for audit. For the development reanalysis, average training replicates within each instance and scenario, then average scenarios within each instance. Pair methods by base instance (80 development instances). Use 10,000 instance bootstrap draws for pointwise 95% intervals and apply Holm correction to the 24 signed-rank tests. The independent test uses 100 base-instance clusters; its bootstrap comparisons are separate from the development tests. For later replay and online comparisons, see the corresponding run protocols for test families and zero handling. Candidate trajectories and repeated decisions are not independent observations.
