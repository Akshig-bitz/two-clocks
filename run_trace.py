"""Run one trace file through an engine and show its timestamp records (live technical check).

    python run_trace.py --trace traces/mini-rehearsal.json            # optimized only
    python run_trace.py --trace <file> --baseline                     # also the baseline

The trace file may be tokenized (like public-inputs.json: "burst" / "pressure" arrays with
prompt_ids) or text (like public-workloads.json: "common", "records", rows with prompt_tokens),
which is tokenized with the pinned target tokenizer.  Each workload is checked token by token
against the oracle; the per-request table shows when every request was released, when its first
token was committed, its time to first token, its largest gap between tokens and whether its
output is exact.  The engine's counters and the first steps of its step log are printed too.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from oracle import oracle_for
from replay import metrics, replay, warmup
from run_practice import TARGET, TARGET_REVISION, factory_for, load_context


def load_trace(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "records" in data:                                   # text manifest -> tokenize
        from transformers import AutoTokenizer
        from benchmark.prepare_inputs import prepare
        data = prepare(data, AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION))
    return {k: v for k, v in data.items() if k in ("burst", "pressure") and v}


def show(name, variant, trial, requests, oracle, pressure):
    tok, com, sch = trial["token_ids"], trial["commit_ms"], trial["scheduled_arrival_ms"]
    print(f"\n[{name}] {variant}" + (f"   trigger at {trial['trigger_ms']:.1f} ms" if pressure else ""))
    print(f"  {'request':<10}{'prompt':>7}{'out':>5}{'released ms':>13}{'1st token ms':>14}{'TTFT ms':>10}"
          f"{'max gap ms':>12}  exact")
    for r in requests:
        rid = r["request_id"]
        c = com[rid]
        gap = max((b - a for a, b in zip(c, c[1:])), default=0.0)
        tag = " (steady)" if pressure and r.get("steady") else ""
        print(f"  {rid:<10}{len(r['prompt_ids']):>7}{r['output_tokens']:>5}{sch[rid]:>13.1f}{c[0]:>14.1f}"
              f"{c[0] - sch[rid]:>10.1f}{gap:>12.1f}  {'yes' if tok[rid] == oracle[rid] else 'NO'}{tag}")
    m = metrics(trial, requests, oracle, pressure)
    print("  summary: " + "  ".join(f"{k}={v:.2f}" for k, v in m.items()))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="traces/mini-rehearsal.json")
    ap.add_argument("--variant", default="optimized")
    ap.add_argument("--baseline", action="store_true", help="also run the baseline for comparison")
    ap.add_argument("--steps", type=int, default=12, help="how many step-log rows to print")
    ap.add_argument("--out", default="results/live.json")
    args = ap.parse_args()

    context = load_context()
    workloads = load_trace(args.trace)
    saved = {}
    for name, requests in workloads.items():
        pressure = name == "pressure"
        oracle = oracle_for(context.target, context.device, requests)
        saved[name] = {}
        for variant in ([args.variant] + (["baseline"] if args.baseline else [])):
            make = factory_for(variant, context)
            warmup(make)
            engine = make()
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            trial = replay(engine, requests, pressure=pressure)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                trial["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            m = show(name, variant, trial, requests, oracle, pressure)
            counters = getattr(engine, "counters", {})
            if counters:
                print("  counters: " + ", ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}"
                                                 for k, v in counters.items()))
            log = getattr(engine, "trace", None)
            if log:
                print(f"  step log (first {min(args.steps, len(log))} of {len(log)} steps):")
                print(f"    {'t ms':>9}{'decoding':>10}{'decode ms':>11}{'prefill layers':>16}{'prefill ms':>12}{'step ms':>9}")
                for row in log[:args.steps]:
                    print(f"    {row[0]:>9.1f}{row[1]:>10}{row[2]:>11.1f}{row[3]:>16}{row[4]:>12.1f}{row[5]:>9.1f}")
            saved[name][variant] = dict(metrics=m, counters=counters, engine_trace=log,
                                        token_ids=trial["token_ids"], commit_ms=trial["commit_ms"],
                                        scheduled_arrival_ms=trial["scheduled_arrival_ms"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(saved))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
