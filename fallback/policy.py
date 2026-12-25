"""Gated fallback. Extra work occurs only after a complete primary-pool miss."""
from time import perf_counter

from ijpr_analysis import BUDGET, candidate, check, choose
from ijpr_repair import repair, validate


def reserve_pool(name, seed, case, reference, count):
    pool = []
    for j in range(count):
        plan = repair(case, reference, j, f"{seed}:{name}:{j}")
        span, cost = validate(case, plan, reference)
        pool.append(candidate(name, seed, "reroute", 0, j, span, cost))
    return pool


def decide(primary, build_pool, count):
    before = choose(primary, "BF", BUDGET)
    if before["n_within_budget"]:
        return before, "not_triggered", 0.0
    start = perf_counter()
    backup = build_pool(count)
    check(sorted(x["repeat"] for x in backup) == list(range(count)), "Incomplete repair pool")
    check(all(x["file_name"] == before["file_name"] and x["eval_seed"] == before["eval_seed"]
              for x in backup), "Unpaired repair pool")
    other = choose(backup, "BF", BUDGET)
    if other["hit_pct"]:
        winner, outcome = other, "rescued"
    elif (other["stability_cost"], other["makespan"]) < (before["stability_cost"], before["makespan"]):
        winner, outcome = other, "reduced_or_tied_violation"
    else:
        winner, outcome = before, "kept_primary_miss"
    return winner, outcome, 1000 * (perf_counter() - start)


def comparisons(name, seed, case, reference, main, routes, k):
    def rebuild(n):
        backup = reserve_pool(name, seed, case, reference, n)
        check(backup == routes[:n], "On-demand repair differs from standalone repair")
        return backup

    def row(label, train, chosen, size, qualification, extra=0, event="baseline", ms=0.):
        return dict(method=label, file_name=name, eval_seed=seed, train_seed=train,
                    source=chosen["model"], repeat=chosen["repeat"],
                    makespan=chosen["makespan"], stability_cost=chosen["stability_cost"],
                    hit_pct=chosen["hit_pct"], excess=chosen["excess"],
                    original_hits=qualification, outcome=event, extra_candidates=extra,
                    total_candidates=size+extra, extra_ms=ms)

    for label, pool in [("shift", routes[:1]), ("reroute", routes)]:
        best = choose(pool, "BF", BUDGET)
        yield row(label, 0, best, len(pool), best["n_within_budget"])
    for train, primary in main.items():
        best = choose(primary, "BF", BUDGET)
        yield row("main", train, best, k, best["n_within_budget"])
        for label, size, capacity in [("gated_shift", k, 1), ("gated_reroute", k, k),
                                      ("capped_shift", k-1, 1)]:
            winner, event, ms = decide(primary[:size], rebuild, capacity)
            hits = sum(r["stability_cost"] <= BUDGET + 1e-6 for r in primary[:size])
            yield row(label, train, winner, size, hits, capacity if not hits else 0, event, ms)
