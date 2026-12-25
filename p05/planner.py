"""Prefix-only forecasting with the frozen HGNN. The simulator owns future events."""
from types import SimpleNamespace

import numpy as np
import torch

from ijpr_analysis import BUDGET, check
from ijpr_repair import slot, validate


def locked(case, started):
    """Restore in-flight ends from observed interruptions, never realised future ends."""
    fixed = {}
    jobs = list(case.release)
    free = [max((b for a,b in outages), default=0.) for outages in case.down]
    for op, (machine, start) in started.items():
        j = case.jobs[op]
        s, end = slot(start, case.proc[op][machine], case.down[machine])
        check(s == start, "Previously started during downtime")
        fixed[op] = (machine, start, end)
        jobs[j] = max(jobs[j], end)
        free[machine] = max(free[machine], end)
    return fixed, jobs, free


def shift(case, now, ref, started):
    fixed, ready, free = locked(case, started)
    plan = [fixed.get(i) for i in range(len(ref))]
    for i in sorted(set(range(len(ref))) - fixed.keys(), key=lambda i:(ref[i][1],i)):
        m, nominal, _ = ref[i]
        j = case.jobs[i]
        start = max(now, nominal, ready[j], free[m])
        end = start + case.proc[i][m]
        plan[i] = (m, start, end)
        ready[j] = free[m] = end
    return plan


def publish_new(case, now, old):
    """Freeze earlier commitments. Insert arriving operations in feasible nominal gaps."""
    ref = list(old)
    used = [[] for _ in case.down]
    ready = list(case.release)
    for i,(m,s,e) in enumerate(old):
        used[m].append((s,e))
        ready[case.jobs[i]] = e
    for i in range(len(old), len(case.jobs)):
        j = case.jobs[i]
        options = []
        for m, d in case.proc[i].items():
            start = max(now, ready[j])
            for a,b in sorted(used[m]):
                if start+d <= a:
                    break
                start = max(start,b)
            options.append((start+d, start, m))
        end, start, m = min(options)
        used[m].append((start,end))
        ref.append((m,start,end))
        ready[j] = end
    return ref


@torch.no_grad()
def rollout(policy, case, now, ref, started, draws):
    """Generate projected schedules only for visible operations. One batch per decision.
    rows are alternative futures of the SAME observation, not other shop instances.
    Use per-row normalisation and inverse CDF sampling for matched random numbers.
    """
    fixed, ready, free = locked(case, started)
    k = len(draws)
    n, nj, nm = len(case.jobs), len(case.release), len(case.down)
    owners = np.array(case.jobs)
    last = np.cumsum(np.bincount(owners))-1
    first = np.r_[0,last[:-1]+1]
    pt = np.zeros((n,nm), np.float32)
    for i, ops in enumerate(case.proc):
        for m,d in ops.items():
            pt[i,m] = d
    link = np.diag(owners[1:] == owners[:-1],1)
    edges = np.broadcast_to(pt, (k,n,nm)).copy()
    next_op = np.tile(first,(k,1))
    jobs = np.tile(np.array(ready,float),(k,1))
    machines = np.tile(np.array(free,float),(k,1))
    elapsed = np.zeros((k,nm))
    plan = np.zeros((k,n,3))
    cost = np.zeros(k)
    if ref is not None:
        rm, rs, re = np.asarray(ref).T
    for i,(m,s,e) in fixed.items():
        plan[:,i] = m,s,e
        next_op[:,owners[i]] += 1
        edges[:,i,:] = 0
        edges[:,i,m] = pt[i,m]
        elapsed[:,m] += pt[i,m]
        if ref is not None:
            cost += abs(s-rs[i])/(re[i]-rs[i]) + (m != rm[i])
    r = np.arange(k)
    idx = r[:,None]
    clock = np.full(k,now,dtype=float)
    state = SimpleNamespace(
        batch_idxes=torch.arange(k), nums_opes_batch=torch.full((k,),n),
        end_ope_biases_batch=torch.from_numpy(last).expand(k,-1),
        ope_pre_adj_batch=torch.from_numpy(link).expand(k,-1,-1),
        ope_sub_adj_batch=torch.from_numpy(link.T).expand(k,-1,-1),
        stability_budget_batch=torch.full((k,),BUDGET))
    # Each remaining operation starts after its job and machine are both free.
    for step in range(n-len(fixed)):
        cur = np.minimum(next_op,last)
        done = next_op > last
        possible = (pt[cur] > 0) & ~done[:,:,None]
        earliest = np.maximum(machines[:,None,:], jobs[:,:,None])
        clock = np.maximum(clock, np.where(possible,earliest,np.inf).min(axis=(1,2)))
        check(np.isfinite(clock).all(), "Stalled rollout")
        state.mask_ma_procing_batch = torch.from_numpy(machines > clock[:,None])
        state.mask_job_procing_batch = torch.from_numpy(jobs > clock[:,None])
        state.mask_job_finish_batch = torch.from_numpy(done)
        state.ope_step_batch = torch.from_numpy(cur)
        state.ope_ma_adj_batch = torch.from_numpy((edges>0).astype(np.int64))
        state.proc_times_batch = torch.from_numpy(edges)
        if ref is not None:
            delta = abs(clock[:,None]-rs[cur])/(re[cur]-rs[cur])
            changes = np.arange(nm) != rm[cur][:,:,None]
            state.candidate_stability_cost_batch = torch.Tensor(delta[:,:,None]+changes)
            state.stability_remaining_batch = torch.Tensor(np.maximum(0,BUDGET-cost/n))
            state.stability_violation_batch = torch.Tensor(np.maximum(0,cost/n-BUDGET))

        degree = np.count_nonzero(edges,axis=2)
        durations = edges.sum(axis=2)/degree
        placed = np.arange(n) < next_op[:,owners]
        cum = np.cumsum(durations,axis=1)
        offsets = cum[idx,cur]-durations[idx,cur]
        predicted = np.maximum(jobs,clock[:,None])[:,owners] + cum-durations-offsets[:,owners]
        starts = np.where(placed,plan[:,:,1],predicted)
        ends = np.where(placed,plan[:,:,2],starts+durations)
        left = (last+1-next_op)[:,owners]
        state.feat_opes_batch = torch.Tensor(np.stack(
            [placed,degree,durations,left,ends[:,last[owners]],starts],axis=1))
        state.feat_mas_batch = torch.Tensor(np.stack(
            [np.count_nonzero(edges,axis=1), machines,
             np.minimum(elapsed,clock[:,None])/(clock[:,None]+1e-9)],axis=1))
        probs = policy.get_action_prob(state,None,flag_sample=False,flag_train=False)[0].numpy()
        check(np.isfinite(probs).all(), "Nonfinite probabilities")
        if ref is None:
            action = probs.argmax(axis=1)
        else:
            cdf = probs.cumsum(axis=1,dtype=float)
            action = (cdf <= draws[:,step,None]*cdf[:, -1:]).sum(axis=1)
        m, j = divmod(action,nj)
        op = cur[r,j]
        check((possible[r,j,m] & (earliest[r,j,m]<=clock)).all(), "Masked action")
        d = pt[op,m]
        plan[r,op,0], plan[r,op,1], plan[r,op,2] = m,clock,clock+d
        elapsed[r,m] += d
        machines[r,m] = jobs[r,j] = clock+d
        next_op[r,j] += 1
        edges[r,op,:] = 0
        edges[r,op,m] = d
        if ref is not None:
            cost += abs(clock-rs[op])/(re[op]-rs[op]) + (m != rm[op])
    return [[(int(m),s,e) for m,s,e in row] for row in plan.tolist()]


def decide(method, policy, case, now, ref, started, rng):
    candidates = []
    if method != "shift":
        size = 19 if method=="shift19" else 20
        draws = rng.random((size,len(case.jobs)-len(started)))
        candidates.extend(rollout(policy,case,now,ref,started,draws))
    if method != "main20":
        candidates.append(shift(case,now,ref,started))
    def rank(i):
        span,cost = validate(case,candidates[i],ref)
        if cost <= BUDGET+1e-6:
            return (0,span,cost,i)
        return (1,cost,span,i)
    winner = min(range(len(candidates)),key=rank)
    selected = candidates[winner]
    check(all(selected[i][:2]==v for i,v in started.items()),"Rewriting executed prefix")
    check(all(s>=now for i,(_,s,_) in enumerate(selected) if i not in started),"Backdated start")
    source = "shift" if method!="main20" and winner==len(candidates)-1 else "graph"
    return selected,source,len(candidates)
