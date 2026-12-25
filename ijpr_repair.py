"""Reference-plan repair for *scenario replay*, not a published solver reproduction."""
import math
import random
from dataclasses import dataclass
from statistics import mean

from ijpr_analysis import check

EPS = 1e-5


@dataclass
class Case:
    jobs: list
    proc: list
    release: tuple
    down: list


def read_case(path, arrival, breakdown):
    lines = [l.split() for l in path.read_text().splitlines() if l.strip()]
    n, m = map(int, lines[0][:2])
    check(n == len(lines)-1 == arrival.num_jobs and m == breakdown.num_machines, str(path))
    jobs, proc, down = [], [], [[] for _ in range(m)]
    for j, line in enumerate(lines[1:]):
        tokens = iter(map(int, line))
        for _ in range(next(tokens)):
            options = {next(tokens)-1: next(tokens) for _ in range(next(tokens))}
            check(options and all(0 <= a < m and t > 0 for a, t in options.items()), str(path))
            jobs.append(j)
            proc.append(options)
        check(next(tokens, None) is None, "Malformed FJS: " + str(path))
    for event in breakdown.events:
        down[event.machine_id].append((event.start_time, event.repair_end_time))
    return Case(jobs, proc, arrival.release_times, down)


def slot(ready, duration, down):
    # A job in process resumes on the same machine. A job not yet started waits.
    start, end = ready, ready + duration
    for a, b in down:
        if end <= a + EPS:
            break
        if start >= b - EPS:
            continue
        if start >= a - EPS:
            start, end = b, b + duration
        else:
            end += b - a
    return start, end


def repair(case, ref, repeat, seed):
    """Serial schedule generation with a fixed reference priority list.

    0: right shift. 1: earliest finish among eligible routes for delayed ops.
    2+: randomised route subset and change hurdle (processing-time units).
    Future downtime is available to this offline benchmark, not predicted.
    """
    rng = random.Random(seed)
    hurdle = 0 if repeat < 2 else rng.uniform(0, 1)
    ready = list(case.release)
    free = [0.] * len(case.down)
    result = [None] * len(ref)
    for op in sorted(range(len(ref)), key=lambda i: (ref[i][1], i)):
        j = case.jobs[op]
        machine, nominal, nominal_end = ref[op]
        earliest = max(nominal, ready[j])
        def window(m):
            return slot(max(free[m], earliest), case.proc[op][m], case.down[m])
        start, finish = window(machine)
        if repeat and finish > nominal_end + EPS:
            best = finish, start, machine
            for alt in sorted(case.proc[op]):
                if alt == machine or (repeat > 1 and rng.random() < 0.35):
                    continue
                a, b = window(alt)
                if b + hurdle * case.proc[op][machine] < finish - EPS:
                    best = min(best, (b, a, alt))
            finish, start, machine = best
        result[op] = (machine, start, finish)
        ready[j] = free[machine] = finish
    return result


def validate(case, schedule, ref):
    """Independently check released-job, machine, precedence and downtime constraints."""
    check(len(schedule) == len(case.jobs) == len(ref), "Wrong operation count")
    ready = list(case.release)
    occupied = [[] for _ in case.down]
    penalties = []
    for i, (machine, start, end) in enumerate(schedule):
        job = case.jobs[i]
        check(machine in case.proc[i] and math.isfinite(start) and math.isfinite(end) and end > start,
              f"Invalid machine or times at operation {i}")
        check(start >= ready[job] - EPS, f"Release/precedence violation at {i}")
        ready[job] = end
        occupied[machine].append((start, end))
        interruption = 0.
        for a, b in case.down[machine]:
            check(not (a - EPS <= start < b - EPS), f"Start during repair at {i}")
            if start < a and end > a + EPS:
                check(end >= b - EPS, f"Completion during repair at {i}")
                interruption += b - a
        check(abs(end - start - interruption - case.proc[i][machine]) <= EPS,
              f"Duration mismatch at {i}: {start}, {end}, {interruption}, {case.proc[i][machine]}")
        m, a, b = ref[i]
        penalties.append(abs(start-a) / max(1e-9, b-a) + int(machine != m))
    for intervals in occupied:
        intervals.sort()
        check(all(l[1] <= r[0]+EPS for l, r in zip(intervals, intervals[1:])), "Machine overlap")
    return max(ready), mean(penalties)


def failure_only_check():
    # Two independent jobs. One interrupted operation and one planned later on the same machine.
    case = Case([0, 1], [{0: 4}, {0: 4, 1: 2}], (0., 0.), [[(2., 7.)], []])
    ref = [(0, 0., 4.), (0, 4., 8.)]
    shifted = repair(case, ref, 0, 0)
    routed = repair(case, ref, 1, 0)
    check(shifted == [(0, 0., 9.), (0, 9., 13.)], "Right shift failed")
    check(routed == [(0, 0., 9.), (1, 4., 6.)], "Rerouting failed")
    return {"shift": validate(case, shifted, ref), "reroute": validate(case, routed, ref)}
