"""Queue adaptations of the due-date-free rules benchmarked by Liu et al.
Not the authors' MARL, simulator, learned weights or original performance.
"""
from statistics import mean

from ijpr_analysis import check
from ijpr_repair import EPS, slot

SOURCE = {
    "doi": "10.1080/00207543.2022.2058432",
    "repo": "https://github.com/RK0731/Deep-reinforcement-learning-for-dynamic-scheduling-of-a-flexible-job-shop",
    "revision": "c4081efc57a1ef6f452b5ffcfdc4c4c16e3753bf",
    "reference": "main_experiment_integrated.py: benchmark_HH; routing.py; sequencing.py; agent_machine.py",
    "scope": "Adapted benchmark pairs only, not the learned agents. Route released operations to eligible "
             "queues. Ties by machine ID / queue order; simultaneous arrivals by job ID. "
             "Use current downtime and nominal backlog, no advance routing on future failures. "
             "Future work = sum of mean eligible durations. Evaluate by replay, not tardiness.",
}
RULES = ("FIFO_EA", "SPT_CT", "SPT_ET", "LWKRSPT_CT", "LWKRSPT_ET", "AVPRO_CT", "AVPRO_ET")


def dispatch(case, rule):
    check(rule in RULES, "Unknown queue pair")
    sequence, route = rule.split("_")
    jobs = [[] for _ in case.release]
    for i, j in enumerate(case.jobs):
        jobs[j].append(i)
    plan = [None] * len(case.jobs)
    queue = [[] for _ in case.down]
    # free is the realised completion time for simulation only; predicted is
    # remaining work without any previously unobserved future breakdown.
    free = [0.] * len(queue)
    busy = [None] * len(queue)
    pending = [(r, j, 0) for j, r in enumerate(case.release)]

    def delay(m):
        remaining, blocked = 0., 0.
        if busy[m] is not None and free[m] > now:
            start, duration = busy[m]
            elapsed = now - start
            for a, b in case.down[m]:
                elapsed -= max(0., min(b, now) - max(a, start))
            remaining = max(0., duration - elapsed)
        for a, b in case.down[m]:
            if a - EPS <= now < b - EPS:
                blocked = b - now
        return remaining + blocked + sum(case.proc[o][m] for o in queue[m])

    def score(o):
        duration = case.proc[o][m]
        if sequence == "FIFO":
            return 0
        if sequence == "SPT":
            return duration
        chain = jobs[case.jobs[o]]
        tail = chain[chain.index(o)+1:]
        rest = sum(mean(case.proc[t].values()) for t in tail)
        if sequence == "LWKRSPT":
            return 2 * duration + rest
        return (duration + rest) / (1 + len(tail))

    finished = 0
    while finished < len(plan):
        wake = [x[0] for x in pending] + [free[m] for m,q in enumerate(queue) if q]
        check(wake, "Stalled dispatch")
        now = min(wake)
        arrivals = sorted(x for x in pending if x[0] <= now)
        pending = [x for x in pending if x[0] > now]
        for _, j, k in arrivals:
            o = jobs[j][k]
            def rank(machine):
                wait = 0 if route == "ET" else delay(machine)
                pt = 0 if route == "EA" else case.proc[o][machine]
                return wait + pt, machine
            machine = min(case.proc[o], key=rank)
            queue[machine].append(o)
            free[machine] = max(now, free[machine])
        for m, q in enumerate(queue):
            if not q or free[m] > now:
                continue
            down = next((b for a,b in case.down[m] if a-EPS <= now < b-EPS), None)
            if down is not None:
                free[m] = down
                busy[m] = None
                continue
            o = min(q, key=score)
            q.remove(o)
            duration = case.proc[o][m]
            start, end = slot(now, duration, case.down[m])
            plan[o] = (m, start, end)
            busy[m], free[m] = (start, duration), end
            j = case.jobs[o]
            k = jobs[j].index(o) + 1
            if k < len(jobs[j]):
                pending.append((end, j, k))
            finished += 1
    return plan
