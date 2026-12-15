"""Offline model of OptimizedEngine's scheduler on the two public traces.

Costs are the T4 measurements from the step logs (decode time per batch size, ~1.45 ms per
prefill layer).  It runs no model, so it is only a guide: it was used to shortlist settings,
and the final choice was made by 3-trial runs on the T4 (results/sweep_*.json).
Usage: python tools/schedule_sim.py
"""
import json, math, sys
from pathlib import Path
W = json.load(open(Path(__file__).resolve().parent.parent / 'public-workloads.json'))
DEC = {1: 35, 2: 54, 3: 67, 4: 78, 5: 92, 6: 108, 7: 126, 8: 146}
LAYER, NL, CH = 1.45, 28, 128

def run(reqs, pressure, policy, order='fifo', admit_hits=False, v2=None):
    t, done_ids, commits = 0.0, set(), {r['request_id']: [] for r in reqs}
    steady = [r['request_id'] for r in reqs if r.get('steady')]
    trig = None
    pending = sorted(reqs, key=lambda r: (r['arrival_ms'] if (not pressure or r.get('steady')) else 1e18, reqs.index(r)))
    waiting, active = [], []
    finished_full, prefix_avail = {}, {}   # (topic,len)->ready ; topic->max prefix len computed
    arr = {}
    def arrival(r):
        if pressure and not r.get('steady'):
            return None if trig is None else trig + r['arrival_ms']
        return r['arrival_ms']
    queue = list(reqs)
    trace = []
    commit0 = []
    def commit(q, tt):
        nonlocal trig
        rid = q['r']['request_id']; commits[rid].append(tt); q['out'] += 1
        if q['out'] >= q['r']['output_tokens']:
            q['done'] = True; done_ids.add(rid)
        if pressure and trig is None and rid in steady and len(commits[rid]) == 4:
            trig = tt
    while len(done_ids) < len(reqs):
        # admit arrivals
        for r in list(queue):
            a = arrival(r)
            if a is not None and a <= t + 1e-9:
                arr[r['request_id']] = a
                waiting.append(dict(r=r, pos=0, layer=0, out=0, pre=True))
                queue.remove(r)
        while waiting and len(active) < 8:
            active.append(waiting.pop(0))
        if admit_hits:
            for q in active:
                r = q['r']
                if q['pre'] and q['pos'] == 0 and q['layer'] == 0 and (r['topic'], r['prompt_tokens']) in finished_full:
                    q['pre'] = False; commit0.append(q)
        if not active:
            nxt = min(arrival(r) for r in queue if arrival(r) is not None)
            t = max(t, nxt); continue
        t0 = t
        for q in commit0: commit(q, t)
        commit0.clear()
        dec = [q for q in active if not q['pre'] and not q.get('done')]
        n = len(dec)
        dms = DEC[n] if n else 0.0
        t += dms
        for q in dec: commit(q, t)
        m = [sum(1 for q in dec if not q.get('done'))]
        if v2 and n:
            G = v2(n)
            budget = max(G - DEC.get(m[0], 0.0), 0.0) if m[0] else G - 0
        else:
            budget = policy(n, dms) if n else 80.0
        spent, layers = 0.0, 0
        while True:
            cand = [q for q in active if q['pre'] and not q.get('done')]
            if order == 'srpt':
                cand.sort(key=lambda q: (q['layer'] == 0, q['r']['prompt_tokens'] - q['pos']))
            q = cand[0] if cand else None
            if q is None: break
            r = q['r']; key = (r['topic'], r['prompt_tokens'])
            if q['pos'] == 0 and q['layer'] == 0:
                if key in finished_full:          # full hit
                    q['pre'] = False; commit(q, t); continue
                avail = prefix_avail.get(r['topic'], 0)
                reuse = min(avail, ((r['prompt_tokens'] - 1) // CH) * CH)
                q['pos'] = reuse
            left = NL - q['layer']
            k = left
            if layers > 0 or budget < LAYER * left:
                k = int(max(budget - spent, 0) // LAYER)
                if layers == 0: k = max(k, 1)
                k = min(k, left)
            if k <= 0: break
            dt = k * LAYER; t += dt; spent += dt; layers += k; q['layer'] += k
            if q['layer'] == NL:
                q['layer'] = 0; q['pos'] += CH
                prefix_avail[r['topic']] = max(prefix_avail.get(r['topic'], 0), q['pos'])
                if q['pos'] >= r['prompt_tokens']:
                    finished_full[key] = True; q['pre'] = False; commit(q, t)
                    if v2 and n and m[0] < 8:
                        budget -= DEC[m[0] + 1] - DEC.get(m[0], 0.0); m[0] += 1
            if spent >= budget: break
        active = [q for q in active if not q.get('done')]
        trace.append((t0, n, dms, layers, t - t0))
    ttft = sorted(commits[r['request_id']][0] - arr[r['request_id']] for r in reqs)
    p95 = lambda xs: sorted(xs)[math.ceil(0.95 * len(xs)) - 1]
    if pressure:
        gaps = [max(b - a for a, b in zip(commits[s], commits[s][1:])) for s in steady]
        return p95(gaps), max(max(c) for c in commits.values()), trace
    return p95(ttft), max(max(c) for c in commits.values()), trace

def gf(g, floor=0.0):
    return lambda n, d: max(max(g * DEC[n], floor) - d, 0.0)

def plan(g, floor=0.0, cap=1e9):
    """plan_next=1: step length target, the budget is planned against the next decode pass"""
    return lambda n: min(max(g * DEC[n], floor), cap)

if __name__ == '__main__':
    rows = [('gap_factor 2', dict(policy=gf(2))), ('gap_factor 1.5', dict(policy=gf(1.5))),
            ('gap_factor 1.25', dict(policy=gf(1.25))),
            ('1.25 + min 130 ms', dict(policy=gf(1.25, 130))),
            ('1.25 + min 150 ms', dict(policy=gf(1.25, 150))),
            ('plan_next, min 130', dict(policy=None, v2=plan(1.25, 130))),
            ('plan_next, min 130, max 160', dict(policy=None, v2=plan(1.25, 130, 160)))]
    for name, kw in rows:
        b = run(W['burst'], False, **kw); p = run(W['pressure'], True, **kw)
        print(f"{name:28s} burst p95 TTFT {b[0]:7.0f}  pressure worst-gap p95 {p[0]:6.1f}  (makespans {b[1]:.0f}/{p[1]:.0f})")
