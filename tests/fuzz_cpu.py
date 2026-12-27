"""Randomized CPU stress test on a tiny Qwen2.   python tests/fuzz_cpu.py [n_traces] [seed]

Random Burst / Streaming-Pressure traces inside the official envelope (1-24 requests,
prompts 1-768 tokens, outputs 1-64, simultaneous and irregular arrivals, repeated prompts,
shared prefixes, near matches, more than eight requests).  Every variant must reproduce the
oracle tokens exactly, never emit more than eight tokens per request per step, and finish.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_tiny_cpu import tiny_context                    # noqa: E402
from baseline import BaselineEngine                              # noqa: E402
from engine import OptimizedEngine                               # noqa: E402
from oracle import oracle_for                                    # noqa: E402
from replay import metrics, replay                               # noqa: E402

VARIANTS = {
    "optimized": lambda c: OptimizedEngine(c),
    "ablation": lambda c: OptimizedEngine(c, decode_mode="single"),
    "one_layer_per_step": lambda c: OptimizedEngine(c, gap_factor=0, idle_ms=0),
    "big_budget": lambda c: OptimizedEngine(c, gap_factor=20, idle_ms=500),
    "min_step": lambda c: OptimizedEngine(c, gap_factor=1.25, min_step_ms=150),
    "plan_next": lambda c: OptimizedEngine(c, plan_next=1, max_step_ms=160),
    "finish": lambda c: OptimizedEngine(c, finish_ms=40),
    "no_prefix": lambda c: OptimizedEngine(c, prefix_cache=0),
    "fast_paths": lambda c: OptimizedEngine(c, fast_head=1, slice_kb=16, slice_min_rows=2),
    "plain_batched": lambda c: OptimizedEngine(c, decode_mode="batched"),
    "baseline": lambda c: BaselineEngine(c),
}


class Guard:
    """wraps an engine: at most 8 emits per request per step, ints only, string ids."""

    def __init__(self, eng):
        self.eng, self.steps = eng, 0

    def step(self, arrivals, emit):
        seen = {}

        def checked(rid, tok):
            assert isinstance(rid, str) and isinstance(tok, int), (rid, tok)
            seen[rid] = seen.get(rid, 0) + 1
            assert seen[rid] <= 8, f"{rid} committed {seen[rid]} tokens in one step"
            emit(rid, tok)
        self.steps += 1
        assert all(set(a) == {"request_id", "arrival_ms", "prompt_ids", "output_tokens"} for a in arrivals)
        self.eng.step(arrivals, checked)


def make_trace(rng, pressure):
    prompts = []

    def new_prompt():
        r = rng.random()
        if prompts and r < 0.25:
            return list(rng.choice(prompts))                                   # repeat
        if prompts and r < 0.5:
            base = rng.choice(prompts)
            cut = rng.randrange(1, len(base) + 1)
            return base[:cut] + [rng.randrange(1, 500) for _ in range(rng.randrange(0, 150))] or [7]
        if prompts and r < 0.6:
            base = list(rng.choice(prompts))
            base[rng.randrange(len(base))] = rng.randrange(1, 500)              # near match
            return base
        return [rng.randrange(1, 500) for _ in range(rng.choice([1, 2, 7, 64, 127, 128, 129, 200, 256, 300, 380]))]

    reqs = []
    n = rng.randrange(5 if pressure else 1, 25)
    for i in range(n):
        steady = pressure and i < 4
        p = [rng.randrange(1, 500) for _ in range(rng.choice([1, 40, 128]))] if steady else new_prompt()
        prompts.append(p)
        arr = 0 if steady else rng.choice([0, 0, rng.randrange(0, 60), rng.randrange(0, 200)])
        out = rng.randrange(12, 25) if steady else rng.randrange(1, 21)
        d = dict(request_id=f"q{i}", arrival_ms=arr, prompt_ids=p[:768], output_tokens=out)
        if pressure:
            d["steady"] = steady
        reqs.append(d)
    if pressure:
        reqs[4]["arrival_ms"] = 0            # at least one delayed request at offset zero
    return reqs


def main():
    n_traces = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ctx = tiny_context(seed)
    rng = random.Random(seed)
    names = list(VARIANTS)
    bad = 0
    for t in range(n_traces):
        pressure = t % 2 == 1
        reqs = make_trace(rng, pressure)
        oracle = oracle_for(ctx.target, ctx.device, reqs)
        for name in (names if t % 6 == 0 else [names[t % len(names)], "optimized"]):
            eng = Guard(VARIANTS[name](ctx))
            trial = replay(eng, reqs, pressure=pressure, deadline_s=60)
            m = metrics(trial, reqs, oracle, pressure)
            ok = m["exact_fraction"] == 1.0
            bad += not ok
            if not ok:
                wrong = [r["request_id"] for r in reqs if trial["token_ids"][r["request_id"]] != oracle[r["request_id"]]]
                print(f"MISMATCH trace {t} {name}: {wrong}")
        print(f"trace {t:2d} {'pressure' if pressure else 'burst   '} n={len(reqs):2d} ok")
    print("FUZZ", "FAILED" if bad else "ALL OK", f"({n_traces} traces, seed {seed})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
