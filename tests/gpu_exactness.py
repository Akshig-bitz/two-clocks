"""Exactness of the real engine on a Colab T4 (Qwen2.5-1.5B, FP16).

    python tests/gpu_exactness.py --traces 4

Random traces built from windows of the public prompts and random token ids (lengths 1-768,
outputs 1-48, repeated prompts and shared prefixes, more than eight requests).  Every variant
must reproduce the oracle exactly.  For any mismatch the script prints the first differing
position and the oracle's top-2 logit gap there (a near tie explains a flip).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import replay                                        # noqa: E402
from run_practice import ensure_inputs, factory_for, load_context  # noqa: E402


@torch.inference_mode()
def oracle_with_gaps(model, device, prompt, n_out, chunk=128):
    cache, pos, logits = DynamicCache(), 0, None
    while pos < len(prompt):
        piece = prompt[pos:pos + chunk]
        pos += len(piece)
        logits = model(input_ids=torch.tensor([piece], device=device), past_key_values=cache,
                       use_cache=True).logits[0, -1]
    toks, gaps = [], []
    for i in range(n_out):
        top = torch.topk(logits.float(), 2).values
        gaps.append(float(top[0] - top[1]))
        toks.append(int(torch.argmax(logits).item()))
        if i + 1 < n_out:
            logits = model(input_ids=torch.tensor([[toks[-1]]], device=device), past_key_values=cache,
                           use_cache=True).logits[0, -1]
    return toks, gaps


def make_trace(rng, sources, vocab, n_req):
    prompts, reqs = [], []
    for i in range(n_req):
        r = rng.random()
        if prompts and r < 0.2:
            p = list(rng.choice(prompts))
        elif prompts and r < 0.35:
            b = rng.choice(prompts)
            p = b[:rng.randrange(1, len(b) + 1)] + [rng.randrange(min(1000, vocab // 2), vocab) for _ in range(rng.randrange(0, 200))]
        else:
            n = rng.choice([1, 9, 100, 128, 129, 300, 512, 640, 768])
            if rng.random() < 0.6:
                s = rng.choice(sources)
                off = rng.randrange(0, max(1, len(s) - n))
                p = (s[off:] + s)[:n]
            else:
                p = [rng.randrange(min(1000, vocab // 2), vocab) for _ in range(n)]
        p = p[:768] or [17]
        prompts.append(p)
        reqs.append(dict(request_id=f"g{i}", arrival_ms=rng.choice([0, 0, 30, 120, 400]),
                         prompt_ids=p, output_tokens=rng.randrange(1, 49)))
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=int, default=4)
    ap.add_argument("--requests", type=int, default=12)
    ap.add_argument("--variants", default="optimized,ablation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/gpu_exactness.json")
    args = ap.parse_args()
    ctx = load_context()
    inputs = ensure_inputs("public-inputs.json")
    sources = [r["prompt_ids"] for r in inputs["pressure"] + inputs["burst"]]
    vocab = min(ctx.target.config.vocab_size, 150000)
    rng = random.Random(args.seed)
    report, total, wrong = [], 0, 0
    for t in range(args.traces):
        reqs = make_trace(rng, sources, vocab, args.requests)
        ref = {r["request_id"]: oracle_with_gaps(ctx.target, ctx.device, r["prompt_ids"], r["output_tokens"])
               for r in reqs}
        for v in args.variants.split(","):
            make = factory_for(v, ctx)
            got = replay(make(), reqs)["token_ids"]
            for r in reqs:
                rid = r["request_id"]
                total += 1
                if got[rid] != ref[rid][0]:
                    wrong += 1
                    i = next(j for j, (a, b) in enumerate(zip(got[rid], ref[rid][0])) if a != b)
                    row = dict(trace=t, variant=v, request=rid, prompt_len=len(r["prompt_ids"]),
                               first_diff=i, oracle_top2_gap=ref[rid][1][i])
                    report.append(row)
                    print("MISMATCH", row, flush=True)
        print(f"trace {t}: {len(reqs)} requests checked", flush=True)
    all_gaps = sorted(g for v in ref.values() for g in v[1])
    print(f"\n{total - wrong}/{total} request outputs exact")
    print("smallest oracle top-2 gaps in the last trace:", [round(g, 4) for g in all_gaps[:5]])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(checked=total, wrong=wrong, mismatches=report), indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
