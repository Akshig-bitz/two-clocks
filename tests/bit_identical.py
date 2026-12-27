"""Is FastQwen (engine.py) bit-identical to transformers' own Qwen2 forward pass?

    python tests/bit_identical.py            # T4: the real model, FP16
    python tests/bit_identical.py --tiny     # CPU: tiny random model

The oracle runs every request alone with transformers.  Here every score and every stored K/V value
of the engine's forward pass is compared with it, not only the chosen tokens:
  1. prefill in 128-token chunks, for aligned and odd prompt lengths,
  2. decode of one request,
  3. exact batched decode of 2 to 8 requests, each row against its own request alone.
"""
import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import DynamicCache                            # noqa: E402
from engine import FastQwen                                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tiny", action="store_true")
ap.add_argument("--steps", type=int, default=6, help="decode steps per request")
ap.add_argument("--slice-kb", type=int, default=0)
ap.add_argument("--slice-min-rows", type=int, default=4)
ap.add_argument("--slice-min-out", type=int, default=64)
args = ap.parse_args()
if args.tiny:
    from tests.test_tiny_cpu import tiny_context
    ctx = tiny_context(3)
else:
    from run_practice import load_context
    ctx = load_context()
model, dev, rng = ctx.target, ctx.device, random.Random(7)
vocab = min(model.config.vocab_size, 150000)
fast = FastQwen(model)
fast.slice_kb, fast.slice_min_rows, fast.slice_min_out = args.slice_kb, args.slice_min_rows, args.slice_min_out
counts = dict(scores=0, kv=0)
bad = []


def same(a, b, what, kind):
    counts[kind] += a.numel()
    if not torch.equal(a, b):
        bad.append(f"{what}: {int((a != b).sum())} of {a.numel()} values differ, largest {float((a.float() - b.float()).abs().max()):.3g}")


def same_kv(cache, kv, n, what):
    for li, layer in enumerate(cache.layers):
        same(layer.keys, kv.k[li][:, :, :n], f"{what}, layer {li} K", "kv")
        same(layer.values, kv.v[li][:, :, :n], f"{what}, layer {li} V", "kv")


with torch.inference_mode():
    hf = lambda ids, cache: model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache,       # noqa: E731
                                  use_cache=True).logits[0, -1]
    state = []
    for n in (1, 7, 127, 128, 129, 200, 256, 385, 640, 768):
        ids = [rng.randrange(1, vocab) for _ in range(n)]
        cache, kv = DynamicCache(), fast.new_kv(n + args.steps + 5)
        for at in range(0, n, 128):
            piece = ids[at:at + 128]
            want, got = hf(piece, cache), fast.prefill(kv, piece, at, need_logits=True)
            same(want, got, f"prefill {n} tokens, chunk at {at}", "scores")
        same_kv(cache, kv, n, f"prefill {n} tokens")
        state.append([cache, kv, n, int(want.argmax())])
    print(f"prefill, 10 prompts of 1-768 tokens: {'identical' if not bad else 'DIFFERENT'}", flush=True)

    before = len(bad)
    for cache, kv, n, tok in state[:3]:
        for s in range(3):
            _, z = fast.decode([kv], [tok], [n + s], return_logits=True)
            want = hf([tok], cache)
            same(want, z[0], f"decode alone, prompt {n}, step {s}", "scores")
            tok = int(want.argmax())
        same_kv(cache, kv, n + 3, f"decode alone, prompt {n}")
    print(f"decode of one request: {'identical' if len(bad) == before else 'DIFFERENT'}", flush=True)

    before, rows = len(bad), state[2:]                           # 8 requests with different lengths
    rows[0][2] += 3                                              # the first one was advanced by 3 above
    for s in range(args.steps):
        B = 8 - s % 7                                            # 8, 7, ... 2 requests
        part = rows[:B]
        _, z = fast.decode([r[1] for r in part], [r[3] for r in part], [r[2] for r in part], return_logits=True)
        for i, r in enumerate(part):
            want = hf([r[3]], r[0])
            same(want, z[i], f"batch of {B}, row {i}", "scores")
            r[3], r[2] = int(want.argmax()), r[2] + 1
    for i, r in enumerate(rows):
        same_kv(r[0], r[1], r[2], f"after batched decode, request {i}")
    print(f"exact batched decode, 8 down to {8 - min(args.steps - 1, 6)} requests: "
          f"{'identical' if len(bad) == before else 'DIFFERENT'}", flush=True)

for line in bad[:12]:
    print("  ", line)
print(f"\ncompared {counts['scores']:,} scores and {counts['kv']:,} stored K/V values: "
      + ("BIT-IDENTICAL to transformers" if not bad else f"{len(bad)} COMPARISONS DIFFER"))
sys.exit(1 if bad else 0)
