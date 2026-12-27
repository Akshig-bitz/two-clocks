"""Write extra Burst / Streaming-Pressure traces that differ from the public ones, to check that the
engine's gains and exactness are not specific to the public workload (the judges also use a private
set).  They use the public text records, so `run_trace.py` tokenizes them like the public trace.

The committed traces use seed 2027 and were made after the engine's settings were final.  (Seed 2026
made the ones used while the engine was being developed; they are in the git history.)

Usage:   python tools/make_variant_traces.py [seed]     (writes traces/variant-*.json)
Then:    python run_trace.py --trace traces/variant-a.json --baseline --out results/live_variant_a.json
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def burst(rng, n, prompt_choices, out_range, spread_ms):
    return [dict(request_id=f"b{i}", arrival_ms=rng.randrange(0, spread_ms + 1, 20),
                 prompt_tokens=rng.choice(prompt_choices), output_tokens=rng.randint(*out_range),
                 topic=rng.randrange(8)) for i in range(n)]


def pressure(rng, steady_out, n_long, long_choices, long_out, spread_ms):
    reqs = [dict(request_id=f"s{i}", arrival_ms=0, prompt_tokens=128, output_tokens=steady_out,
                 topic=rng.randrange(8), steady=True) for i in range(4)]
    reqs += [dict(request_id=f"p{i}", arrival_ms=rng.randrange(0, spread_ms + 1, 20),
                  prompt_tokens=rng.choice(long_choices), output_tokens=rng.randint(*long_out),
                  topic=rng.randrange(8)) for i in range(n_long)]
    reqs[4]["arrival_ms"] = 0                       # as in the brief: one long request at the trigger
    return reqs


def main():
    public = json.loads((ROOT / "public-workloads.json").read_text())
    base = {"common": public["common"], "records": public["records"]}
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 2027)
    variants = {
        # more, shorter requests of any length arriving over a longer window, longer answers
        "a": dict(burst=burst(rng, 16, range(40, 400), (16, 40), 400),
                  pressure=pressure(rng, 48, 6, [384, 512, 640], (8, 24), 200)),
        # fewer, longer prompts; long requests trickle in over 600 ms
        "b": dict(burst=burst(rng, 10, [256, 512, 640, 768], (8, 32), 160),
                  pressure=pressure(rng, 64, 8, [640, 768], (12, 16), 600)),
        # everything at once: 20 requests in the burst, 10 long prompts at the trigger
        "c": dict(burst=burst(rng, 20, [96, 128, 256, 512], (12, 24), 0),
                  pressure=pressure(rng, 40, 10, [512, 768], (8, 16), 0)),
        # light load: few requests, so few rows decode together
        "d": dict(burst=burst(rng, 5, [128, 256, 512], (16, 32), 80),
                  pressure=pressure(rng, 48, 2, [768], (16, 16), 60)),
        # trickle: arrivals spread out over seconds
        "e": dict(burst=[dict(request_id=f"b{i}", arrival_ms=300 * i, prompt_tokens=rng.choice([128, 256, 512]),
                              output_tokens=24, topic=rng.randrange(8)) for i in range(10)],
                  pressure=pressure(rng, 48, 4, [512, 768], (8, 16), 900)),
    }
    for name, v in variants.items():
        path = ROOT / "traces" / f"variant-{name}.json"
        path.write_text(json.dumps({**base, **v}, indent=1))
        print("wrote", path.relative_to(ROOT), f"(burst {len(v['burst'])}, pressure {len(v['pressure'])})")


if __name__ == "__main__":
    main()
