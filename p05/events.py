"""Only the clock and final feasibility checker have access to the full calendar."""
from time import perf_counter

import numpy as np

from ijpr_analysis import BUDGET, check, digest
from ijpr_repair import Case, validate
from .planner import decide, locked, publish_new, rollout

REPAIR_ESTIMATE = 2.


def observe(world, now):
    # Arrivals are ordered by job id and operation numbering is contiguous.
    release = tuple(t for t in world.release if t <= now)
    size = sum(j < len(release) for j in world.jobs)
    down = []
    failed = False
    for outages in world.down:
        known = []
        for start, end in outages:
            if start <= now:
                if end > now:
                    failed = True
                    end = now + REPAIR_ESTIMATE
                known.append((start, end))
        down.append(known)
    return Case(world.jobs[:size],world.proc[:size],release,down),failed


def initial(policy, world):
    seen, _ = observe(world,0.)
    clean = Case(seen.jobs,seen.proc,seen.release,[[] for _ in seen.down])
    ref = rollout(policy,clean,0.,None,{},np.zeros((1,len(clean.jobs))))[0]
    validate(clean,ref,ref)
    return ref


def simulate(world, baseline, policy, method, stream):
    check(method in ("main20","shift19","shift"),"Unknown planner")
    future = set(world.release)
    for calendar in world.down:
        for a,b in calendar:
            future.update((a,b))
    ref, started, log = list(baseline), {}, []
    now = 0.
    while len(started) < len(world.jobs):
        seen, broken = observe(world,now)
        if len(ref) < len(seen.jobs):
            ref = publish_new(seen,now,ref)
        if len(seen.jobs)>len(started):
            rng = np.random.default_rng([*stream,round(now*1e6)])
            t0 = perf_counter()
            plan, source, count = decide(method,policy,seen,now,ref,started,rng)
            ms = (perf_counter()-t0)*1000
            span,cost = validate(seen,plan,ref)
            log.append(dict(time=now, visible_jobs=len(seen.release), visible_ops=len(ref),
                            frozen=len(started), failed=broken, source=source, candidates=count,
                            predicted_makespan=span,predicted_cost=cost,decision_ms=ms,
                            forecast_hash=digest(plan),reference_hash=digest(ref)))
        else:
            plan = []
        # Reveal the next external event only AFTER the candidate decision.
        stop = min((t for t in future if t>now),default=float("inf"))
        if broken and plan:
            stop = min(stop,now+REPAIR_ESTIMATE)
        for i,(m,s,_) in enumerate(plan):
            if i not in started and s<stop:
                started[i]=(m,s)
        if stop == float("inf"):
            check(len(started)==len(world.jobs),"Incomplete final plan")
            break
        now = stop
    # Realised end times include even failures occurring after the final dispatch.
    fixed,_,_ = locked(world,started)
    realised = [fixed[i] for i in range(len(world.jobs))]
    clean = Case(world.jobs,world.proc,world.release,[[] for _ in world.down])
    validate(clean,ref,ref)
    span,cost = validate(world,realised,ref)
    return dict(method=method,makespan=span,stability_cost=cost,
                hit_pct=100*int(cost<=BUDGET+1e-6),excess=max(0.,cost-BUDGET),
                decisions=len(log),candidates=sum(x["candidates"] for x in log),
                shift_choices=sum(x["source"]=="shift" for x in log),
                decision_ms=sum(x["decision_ms"] for x in log),
                reference=ref,schedule=realised,history=log)
