"""Run the practice experiment on a Colab T4 and write results/practice.json.

    python run_practice.py                    # baseline, optimized and ablation, 3 trials each

Other variants, settings or workloads can be compared in one session, for example:
    python run_practice.py --variants baseline,optimized,optimized:min_step_ms=0 --out results/try.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from baseline import BaselineEngine
from oracle import oracle_for
from replay import metrics, replay, warmup

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def ensure_inputs(path):
    """read the tokenized public inputs; create them from public-workloads.json if missing."""
    p = Path(path)
    if not p.exists():
        from transformers import AutoTokenizer
        from benchmark.prepare_inputs import PUBLIC_DATA, prepare
        tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
        data = prepare(json.loads(Path(PUBLIC_DATA).read_text(encoding="utf-8")), tok)
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return json.loads(p.read_text())


def load_context():
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    return SimpleNamespace(target=model, device="cuda", eos_id=int(eos), max_active=8)


def factory_for(variant, context):
    """variant = baseline | optimized | ablation, optionally with engine options,
    e.g. optimized:gap_factor=3+idle_ms=60  (several options joined by '+', because ','
    separates variants; used to compare settings in one GPU session)."""
    name, _, opts = variant.partition(":")
    def val(v):
        try:
            return float(v)
        except ValueError:
            return v
    kw = {k: val(v) for k, v in (p.split("=") for p in opts.replace("+", ",").split(",") if p)}
    if name == "baseline":
        return lambda: BaselineEngine(context)
    import submission
    return lambda: submission.make_engine(context, name, **kw)


def run_variant(context, variant, requests, pressure, trials):
    make = factory_for(variant, context)
    warmup(make)
    out = []
    for _ in range(trials):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        engine = make()
        trial = replay(engine, requests, pressure=pressure)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            trial["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        else:
            trial["peak_allocated_mib"] = 0.0
        trial["counters"] = getattr(engine, "counters", {})
        # per-step log: (t_ms, n_decoding, decode_ms, prefill_layers, prefill_ms, step_ms)
        trial["engine_trace"] = getattr(engine, "trace", None)
        out.append(trial)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--variants", default="baseline,optimized,ablation")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", default="results/practice.json")
    ap.add_argument("--trace", default=None,
                    help="run another workload file instead of the public pair, e.g. traces/variant-d.json")
    args = ap.parse_args()

    if args.trace:
        from run_trace import load_trace
        inputs = load_trace(args.trace)
    else:
        inputs = ensure_inputs(args.inputs)
    context = load_context()
    import transformers
    result = dict(environment=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                                   transformers=transformers.__version__, target_revision=TARGET_REVISION),
                  workloads={})
    summary = {}
    for name, pressure in (("burst", False), ("pressure", True)):
        requests = inputs[name]
        print(f"[{name}] computing oracle ...", flush=True)
        oracle = oracle_for(context.target, context.device, requests)
        result["workloads"][name] = {}
        for variant in args.variants.split(","):
            print(f"[{name}] running {variant} x{args.trials} ...", flush=True)
            trials = run_variant(context, variant, requests, pressure, args.trials)
            result["workloads"][name][variant] = dict(trials=[
                dict(peak_allocated_mib=t["peak_allocated_mib"], token_ids=t["token_ids"],
                     scheduled_arrival_ms=t["scheduled_arrival_ms"], commit_ms=t["commit_ms"],
                     counters=t["counters"], engine_trace=t["engine_trace"]) for t in trials])
            ms = [metrics(t, requests, oracle, pressure) for t in trials]
            summary[f"{name}/{variant}"] = ms
            for i, m in enumerate(ms):
                print(f"  trial {i}: " + "  ".join(f"{k}={v:.2f}" for k, v in m.items()), flush=True)
            c = trials[0]["counters"] or {}
            if "decode_mode" in c:
                print(f"  decode mode: {c['decode_mode']}   exact batching self-check: {c.get('exact_batching')}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result))
    out = Path(args.out)                      # results/practice.json -> results/practice_summary.json
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
