"""Prefix-aware selector; it changes ranking only, not the P0-5 candidate pool."""
import numpy as np

from ijpr_analysis import BUDGET, check
from ijpr_repair import validate
from p05.planner import rollout, shift


PREFIX_K = 5


def prefix_horizon(case, schedule, now, started, k=PREFIX_K):
    """Completion horizon of the next k not-yet-started visible operations.

    Candidates are ranked by their own planned start times; no external-event
    timestamp, future job, or realised repair duration enters this calculation.
    """
    check(k > 0, "Prefix length must be positive")
    pending = [i for i in range(len(case.jobs)) if i not in started]
    pending.sort(key=lambda i: (schedule[i][1], i))
    chosen = pending[:k]
    if not chosen:
        return 0.
    return max(float(schedule[i][2]) for i in chosen) - float(now)


def decide(policy, case, now, reference, started, rng, method="prefix19"):
    """Pick among the fixed 19-graph + 1-right-shift pool using H_5.

    The full visible schedule remains subject to the original B=1.7 stability
    budget and feasibility checks. Among budget-feasible candidates, minimise
    H_5, then full stability cost and full makespan. If none is feasible,
    minimise full stability cost, then H_5 and full makespan.
    """
    check(method in ("prefix19", "full19"), "Unknown P0-6B candidate selector")
    n_unstarted = len(case.jobs) - len(started)
    draws = rng.random((19, n_unstarted))
    candidates = rollout(policy, case, now, reference, started, draws)
    candidates.append(shift(case, now, reference, started))
    details = []
    for i, schedule in enumerate(candidates):
        span, cost = validate(case, schedule, reference)
        horizon = prefix_horizon(case, schedule, now, started)
        feasible = cost <= BUDGET + 1e-6
        details.append((schedule, span, cost, horizon, feasible, i))
    if method == "full19":
        winner = min(details, key=lambda x: (0, x[1], x[2], x[5]) if x[4]
                     else (1, x[2], x[1], x[5]))
    elif any(x[4] for x in details):
        winner = min((x for x in details if x[4]),
                     key=lambda x: (x[3], x[2], x[1], x[5]))
    else:
        winner = min(details, key=lambda x: (x[2], x[3], x[1], x[5]))
    selected, span, cost, horizon, feasible, index = winner
    check(all(selected[i][:2] == value for i, value in started.items()),
          "Prefix selector rewrote an already-started operation")
    check(all(s >= now for i, (_, s, _) in enumerate(selected) if i not in started),
          "Prefix selector backdated an operation")
    source = "shift" if index == len(candidates)-1 else "graph"
    return selected, source, len(candidates), span, cost, horizon, feasible


def choose_from_candidates(candidates, case, now, reference, started, method="prefix19"):
    """Small deterministic entry point used by unit tests and audits."""
    check(len(candidates) == 20, "Expected 19 graph candidates plus right-shift")
    details = []
    for i, schedule in enumerate(candidates):
        span, cost = validate(case, schedule, reference)
        horizon = prefix_horizon(case, schedule, now, started)
        feasible = cost <= BUDGET + 1e-6
        details.append((schedule, span, cost, horizon, feasible, i))
    if method == "full19":
        winner = min(details, key=lambda x: (0, x[1], x[2], x[5]) if x[4]
                     else (1, x[2], x[1], x[5]))
    elif method == "prefix19" and any(x[4] for x in details):
        winner = min((x for x in details if x[4]),
                     key=lambda x: (x[3], x[2], x[1], x[5]))
    else:
        winner = min(details, key=lambda x: (x[2], x[3], x[1], x[5]))
    return winner
