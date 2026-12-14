"""Our copy of the judge: releases requests on time, calls engine.step, timestamps every
word the engine hands back, and computes the scores."""
from __future__ import annotations

import math
import time


def p95(values):
    """nearest-rank p95: sort, take the value at position ceil(0.95 * n)"""
    s = sorted(values)
    return s[math.ceil(0.95 * len(s)) - 1]


class ReplayError(RuntimeError):
    pass


def replay(engine, requests, pressure=False, deadline_s=90.0):
    """Burst: every request is released at its arrival_ms.
    Pressure: steady requests are released at their arrival_ms; the others are held back
    until the first steady request writes its 4th word (the trigger); their arrival_ms is
    then a delay added to the trigger time."""
    spec = {r["request_id"]: r for r in requests}
    order = {r["request_id"]: i for i, r in enumerate(requests)}
    steady = {r["request_id"] for r in requests if r.get("steady")} if pressure else set()
    held = [r for r in requests if pressure and r["request_id"] not in steady]
    timed = [r for r in requests if not (pressure and r["request_id"] not in steady)]

    sched = {r["request_id"]: float(r["arrival_ms"]) for r in timed}
    queue = sorted(timed, key=lambda r: (float(r["arrival_ms"]), order[r["request_id"]]))
    tokens = {rid: [] for rid in spec}
    commits = {rid: [] for rid in spec}
    info = {"trigger_ms": None}
    t0 = time.perf_counter()

    def now():
        return (time.perf_counter() - t0) * 1000.0

    def emit(rid, tok):                                   # the engine hands back one word
        t = now()
        if rid not in spec:
            raise ReplayError(f"emit for unknown request {rid!r}")
        if len(tokens[rid]) >= spec[rid]["output_tokens"]:
            raise ReplayError(f"{rid} emitted more tokens than its budget")
        tokens[rid].append(int(tok))
        commits[rid].append(t)
        if pressure and info["trigger_ms"] is None and rid in steady and len(commits[rid]) == 4:
            info["trigger_ms"] = t                         # the trigger: release the held requests
            for r in held:
                sched[r["request_id"]] = t + float(r["arrival_ms"])
            queue.extend(held)
            queue.sort(key=lambda r: (sched[r["request_id"]], order[r["request_id"]]))

    def finished(rid):
        return len(tokens[rid]) == spec[rid]["output_tokens"]

    released = 0
    while True:
        t = now()
        if t > deadline_s * 1000:
            raise ReplayError("replay exceeded the deadline")
        due = []
        while queue and sched[queue[0]["request_id"]] <= t:
            due.append(queue.pop(0))
        released += len(due)
        outstanding = released - sum(finished(rid) for rid in spec)
        if due or outstanding > 0:                         # there is work: call the engine
            engine.step([dict(request_id=r["request_id"], arrival_ms=sched[r["request_id"]],
                              prompt_ids=r["prompt_ids"], output_tokens=r["output_tokens"])
                         for r in due], emit)
            if all(finished(rid) for rid in spec):
                break
        elif queue:                                        # nothing to do: wait for the next release
            wait = sched[queue[0]["request_id"]] - now()
            if wait > 1.0:
                time.sleep((wait - 1.0) / 1000.0)
        else:
            raise ReplayError("no work left but some requests are unfinished")
    return dict(token_ids=tokens, commit_ms=commits, scheduled_arrival_ms=sched,
                trigger_ms=info["trigger_ms"])


def warmup(engine_factory):
    """two small requests before timing, as the contest prescribes"""
    reqs = [dict(request_id="w0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
            dict(request_id="w1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3)]
    replay(engine_factory(), reqs)


def metrics(trial, requests, oracle, pressure):
    """turn recorded times into scores"""
    spec = {r["request_id"]: r for r in requests}
    tok, com, sch = trial["token_ids"], trial["commit_ms"], trial["scheduled_arrival_ms"]
    exact = sum(tok[rid] == oracle[rid] for rid in spec) / len(spec)
    ttft = [com[rid][0] - sch[rid] for rid in spec]
    makespan = max(c[-1] for c in com.values()) - min(sch.values())
    m = dict(exact_fraction=exact, makespan_ms=makespan, ttft_p95_ms=p95(ttft),
             peak_allocated_mib=trial.get("peak_allocated_mib", 0.0))
    if pressure:
        worst = []
        for r in requests:
            if r.get("steady"):
                c = com[r["request_id"]]
                worst.append(max(b - a for a, b in zip(c, c[1:])))
        m["worst_gap_p95_ms"] = p95(worst)
    return m