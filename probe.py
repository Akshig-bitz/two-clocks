"""Measurements that decide the design of the optimized engine. Run on a Colab T4:

    python probe.py --inputs public-inputs.json

Part A  timing: is a forward pass limited by the CPU (launching kernels) or by the GPU?
Part B  numerics: how often do batching / other chunk sizes change the greedy tokens
        compared with the oracle (batch-1, 128-token chunks)? Also: how close are the
        top-2 logits (near ties) in the oracle itself?
Part C  pipelining: launch the decode forwards of 8 requests back-to-back and sync
        once per round (same kernels, so tokens must stay identical).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from run_practice import TARGET_REVISION, load_context

CUDA = torch.cuda.is_available()


def sync():
    if CUDA:
        torch.cuda.synchronize()


def rid(rng, vocab):
    """random token id that is valid for this model"""
    return rng.randrange(min(1000, vocab // 2), min(vocab, 50000))


def med(xs):
    return st.median(xs) if xs else float("nan")


def timed(fn):
    """-> (result, cpu_launch_ms, total_ms). If launch ~ total the GPU is waiting for the CPU."""
    sync()
    t0 = time.perf_counter()
    out = fn()
    t1 = time.perf_counter()
    sync()
    t2 = time.perf_counter()
    return out, (t1 - t0) * 1e3, (t2 - t0) * 1e3


def gpu_kernel_ms(fn):
    """Sum of GPU kernel time of fn() using the profiler (None if unavailable)."""
    if not CUDA:
        return None
    try:
        from torch.profiler import ProfilerActivity, profile
        sync()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            fn()
            sync()
        tot = 0.0
        for e in p.key_averages():
            tot += getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0))
        return tot / 1e3
    except Exception as ex:  # noqa: BLE001
        print("  (profiler unavailable:", ex, ")")
        return None


def make_prompts(ctx, inputs, n, length, rng):
    """half: windows of the public natural-text prompts, half: random token ids."""
    streams = [r["prompt_ids"] for r in inputs["pressure"] if len(r["prompt_ids"]) >= 700]
    vocab = ctx.target.config.vocab_size
    out = []
    for i in range(n):
        if i % 2 == 0 and streams:
            s = rng.choice(streams)
            off = rng.randrange(0, len(s) - length)
            out.append(("text", s[off:off + length]))
        else:
            out.append(("random", [rid(rng, vocab) for _ in range(length)]))
    return out


@torch.inference_mode()
def run_batch1(model, device, prompt, n_out, chunk):
    cache, pos, logits = DynamicCache(), 0, None
    while pos < len(prompt):
        piece = prompt[pos:pos + chunk]
        pos += len(piece)
        logits = model(input_ids=torch.tensor([piece], device=device), past_key_values=cache,
                       use_cache=True).logits[0, -1]
    toks, gaps = [], []
    for step in range(n_out):
        top2 = torch.topk(logits.float(), 2).values
        gaps.append(float(top2[0] - top2[1]))
        toks.append(int(torch.argmax(logits).item()))
        if step + 1 < n_out:
            logits = model(input_ids=torch.tensor([[toks[-1]]], device=device), past_key_values=cache,
                           use_cache=True).logits[0, -1]
    return toks, gaps


@torch.inference_mode()
def run_batched(model, device, prompts, n_out):
    out = model(input_ids=torch.tensor(prompts, device=device), use_cache=True)
    cache, toks = out.past_key_values, [torch.argmax(out.logits[:, -1], -1)]
    for _ in range(n_out - 1):
        out = model(input_ids=toks[-1][:, None], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        toks.append(torch.argmax(out.logits[:, -1], -1))
    return torch.stack(toks, 1).tolist()


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


@torch.inference_mode()
def part_a(model, device, base_len, results):
    vocab = model.config.vocab_size
    print("\n== Part A: timing (ms per forward, median) ==")
    prompt = [rid(random.Random(0), vocab) for _ in range(base_len)]

    def fresh_cache():
        c = DynamicCache()
        model(input_ids=torch.tensor([prompt], device=device), past_key_values=c, use_cache=True)
        return c

    def row(name, fn_factory, reps):
        launch, total = [], []
        for i in range(reps + 3):
            _, l, t = timed(fn_factory())
            if i >= 3:
                launch.append(l)
                total.append(t)
        k = gpu_kernel_ms(fn_factory())
        r = dict(cpu_launch_ms=med(launch), total_ms=med(total), gpu_kernel_ms=k)
        results[name] = r
        ks = "n/a" if k is None else f"{k:7.1f}"
        print(f"  {name:<22} launch={r['cpu_launch_ms']:7.1f}  total={r['total_ms']:7.1f}  gpu_kernels={ks}")

    cache = fresh_cache()
    row("decode batch1", lambda: (lambda: model(input_ids=torch.tensor([[17]], device=device),
                                                 past_key_values=cache, use_cache=True)), 25)
    for c in (32, 64, 128, 256):
        cache = fresh_cache()
        ids = torch.tensor([[17] * c], device=device)
        row(f"prefill chunk {c}", lambda ids=ids, cache=cache: (lambda: model(
            input_ids=ids, past_key_values=cache, use_cache=True)), 5)
    for b in (2, 4, 8):
        out = model(input_ids=torch.tensor([prompt] * b, device=device), use_cache=True)
        cache = out.past_key_values
        ids = torch.full((b, 1), 17, device=device)
        row(f"decode batch{b} (HF)", lambda ids=ids, cache=cache: (lambda: model(
            input_ids=ids, past_key_values=cache, use_cache=True)), 15)


def part_b(ctx, inputs, n_prompts, n_out, length, results):
    print("\n== Part B: numerics vs the oracle (batch 1, 128-token chunks) ==")
    model, device = ctx.target, ctx.device
    rng = random.Random(123)
    prompts = make_prompts(ctx, inputs, n_prompts, length, rng)
    oracle, gaps = [], []
    t0 = time.time()
    for g, p in prompts:
        toks, gp = run_batch1(model, device, p, n_out, 128)
        oracle.append(toks)
        gaps.append((g, gp))
    print(f"  oracle done for {len(prompts)} prompts x {n_out} tokens in {time.time() - t0:.0f}s")

    print("  near ties in the oracle (share of tokens whose top-2 logit gap is below x):")
    for group in ("text", "random"):
        allg = [x for g, gp in gaps if g == group for x in gp]
        if not allg:
            continue
        line = "  ".join(f"<{th}: {100 * sum(x < th for x in allg) / len(allg):.2f}%"
                         for th in (0.0001, 0.02, 0.05, 0.1, 0.25))
        print(f"    {group:<7} n={len(allg)}  {line}")
        results[f"near_ties_{group}"] = {str(th): sum(x < th for x in allg) / len(allg)
                                         for th in (0.0001, 0.02, 0.05, 0.1, 0.25)}

    def compare(name, got):
        bad = [(i, first_diff(got[i], oracle[i])) for i in range(len(prompts)) if got[i] != oracle[i]]
        tot = sum(len(g) for g in got)
        print(f"  {name:<28} requests differing: {len(bad)}/{len(prompts)}   "
              f"first-diff positions: {[d for _, d in bad][:8]}")
        results[f"mismatch_{name}"] = dict(requests=len(bad), of=len(prompts), tokens=tot)

    for c in (32, 64, 256):
        compare(f"batch1 chunk {c}", [run_batch1(model, device, p, n_out, c)[0] for _, p in prompts])
    got = []
    for i in range(0, len(prompts), 8):
        got += run_batched(model, device, [p for _, p in prompts[i:i + 8]], n_out)
    compare("batched x8 (prefill+decode)", got)
    got = []
    for i in range(0, len(prompts), 2):
        got += run_batched(model, device, [p for _, p in prompts[i:i + 2]], n_out)
    compare("batched x2 (prefill+decode)", got)


@torch.inference_mode()
def part_c(ctx, rounds, results):
    print("\n== Part C: pipelining 8 batch-1 decode forwards per round ==")
    model, device = ctx.target, ctx.device
    rng = random.Random(5)
    vocab = model.config.vocab_size
    prompts = [[rid(rng, vocab) for _ in range(256)] for _ in range(8)]

    def build():
        caches, first = [], []
        for p in prompts:
            c = DynamicCache()
            lg = None
            for s in range(0, 256, 128):
                lg = model(input_ids=torch.tensor([p[s:s + 128]], device=device), past_key_values=c,
                           use_cache=True).logits[0, -1]
            caches.append(c)
            first.append(int(torch.argmax(lg).item()))
        return caches, first

    def run(mode):
        caches, last = build()
        streams = [[t] for t in last]
        times = []
        for _ in range(rounds):
            sync()
            t0 = time.perf_counter()
            if mode == "sequential":
                for i, c in enumerate(caches):
                    lg = model(input_ids=torch.tensor([[last[i]]], device=device), past_key_values=c,
                               use_cache=True).logits[0, -1]
                    last[i] = int(torch.argmax(lg).item())
            else:
                outs = []
                for i, c in enumerate(caches):
                    lg = model(input_ids=torch.tensor([[last[i]]], device=device), past_key_values=c,
                               use_cache=True).logits[0, -1]
                    outs.append(torch.argmax(lg))
                last = torch.stack(outs).tolist()
            times.append((time.perf_counter() - t0) * 1e3)
            for i in range(8):
                streams[i].append(last[i])
        return med(times[2:]), streams

    t_seq, s_seq = run("sequential")
    t_pipe, s_pipe = run("pipelined")
    print(f"  sequential  : {t_seq:7.1f} ms per round of 8 decodes")
    print(f"  pipelined   : {t_pipe:7.1f} ms per round of 8 decodes")
    print(f"  identical tokens: {s_seq == s_pipe}")
    results["pipelining"] = dict(sequential_ms=t_seq, pipelined_ms=t_pipe, identical=s_seq == s_pipe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--n-out", type=int, default=40)
    ap.add_argument("--out", default="results/probe.json")
    ap.add_argument("--tiny", action="store_true", help="CPU smoke test with a random tiny model")
    args = ap.parse_args()
    inputs = json.loads(Path(args.inputs).read_text())
    if args.tiny:
        from tests.test_tiny_cpu import tiny_context
        ctx, length, rounds = tiny_context(), 192, 4
        base_len = 64
    else:
        ctx, length, rounds = load_context(), 192, 12
        base_len = 256
    results = {"gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "target_revision": TARGET_REVISION}
    part_a(ctx.target, ctx.device, base_len, results)
    part_c(ctx, rounds, results)
    part_b(ctx, inputs, args.n_prompts, args.n_out, length, results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
