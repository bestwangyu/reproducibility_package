"""P0-6B rollout with decisions made only from currently visible state."""
import numpy as np
from time import perf_counter

from ijpr_analysis import BUDGET, check, digest
from ijpr_repair import Case, validate
from p05.events import REPAIR_ESTIMATE, initial, observe
from p05.planner import locked, publish_new
from p06b.planner import decide


def simulate(world, baseline, policy, method, stream):
    check(method in ("prefix19", "full19", "main20", "shift"), "Unknown P0-6B method")
    future = set(world.release)
    for calendar in world.down:
        for start, end in calendar:
            future.update((start, end))
    reference, started, history = list(baseline), {}, []
    now = 0.
    while len(started) < len(world.jobs):
        seen, broken = observe(world, now)
        if len(reference) < len(seen.jobs):
            reference = publish_new(seen, now, reference)
        if len(seen.jobs) > len(started):
            rng = np.random.default_rng([*stream, round(now*1e6)])
            t0 = perf_counter()
            if method == "main20":
                from p05.planner import decide as p05_decide
                plan, source, count = p05_decide("main20", policy, seen, now,
                                                reference, started, rng)
                span, cost = validate(seen, plan, reference)
                horizon = None
            elif method == "shift":
                from p05.planner import decide as p05_decide
                plan, source, count = p05_decide("shift", policy, seen, now,
                                                reference, started, rng)
                span, cost = validate(seen, plan, reference)
                horizon = None
            else:
                plan, source, count, span, cost, horizon, _ = decide(
                    policy, seen, now, reference, started, rng, method)
            decision_ms = (perf_counter()-t0)*1000
            validate(seen, plan, reference)
            history.append(dict(time=now, visible_jobs=len(seen.release),
                                visible_ops=len(reference), frozen=len(started),
                                failed=broken, source=source, candidates=count,
                                predicted_makespan=span, predicted_cost=cost,
                                predicted_h5=horizon, decision_ms=decision_ms,
                                forecast_hash=digest(plan), reference_hash=digest(reference)))
        else:
            plan = []
        # The next external event is observed only after the candidate is chosen.
        stop = min((t for t in future if t > now), default=float("inf"))
        if broken and plan:
            stop = min(stop, now+REPAIR_ESTIMATE)
        for i, (machine, start, _) in enumerate(plan):
            if i not in started and start < stop:
                started[i] = (machine, start)
        if stop == float("inf"):
            check(len(started) == len(world.jobs), "Incomplete final plan")
            break
        now = stop
    fixed, _, _ = locked(world, started)
    realised = [fixed[i] for i in range(len(world.jobs))]
    clean = Case(world.jobs, world.proc, world.release, [[] for _ in world.down])
    validate(clean, reference, reference)
    makespan, stability_cost = validate(world, realised, reference)
    return dict(method=method, makespan=makespan, stability_cost=stability_cost,
                hit_pct=100*int(stability_cost <= BUDGET+1e-6),
                excess=max(0., stability_cost-BUDGET), decisions=len(history),
                candidates=sum(h["candidates"] for h in history),
                shift_choices=sum(h["source"] == "shift" for h in history),
                decision_ms=sum(h["decision_ms"] for h in history),
                reference=reference, schedule=realised, history=history)
