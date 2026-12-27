"""CPU tests of the two decode shortcuts:   python tests/test_fast_paths_cpu.py

1. Quick vocabulary projection.  On the T4 a batched product differs from the one-row product in
   the last digits.  Here that is imitated by adding noise to every batched lm_head result.  The
   engine must still give the oracle's tokens, because close calls are recomputed alone.  With the
   safety margin set to zero the same noise must change tokens, which shows the test can fail.
2. Weight slices (an option that is off).  Cutting the weight matrices must not change the numbers.
   On the T4 they are bit-identical; a CPU may choose another way of adding, so here a difference in
   the last digits is allowed and reported.
"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine as E                                               # noqa: E402
from tests.fuzz_cpu import Guard, make_trace                     # noqa: E402
from tests.test_tiny_cpu import tiny_context                     # noqa: E402
from oracle import oracle_for                                    # noqa: E402
from replay import replay                                        # noqa: E402

NOISE = 0.002                   # the tiny model's scores are about 15 times closer together than Qwen's,
MARGIN = 8 * NOISE              # so noise and margin are scaled down together (the engine uses 8x too)


class NoisyHead(torch.nn.Module):
    """lm_head whose results are slightly off whenever it gets more than one row at once"""

    def __init__(self, head, size):
        super().__init__()
        self.head, self.size, self.weight, self.bias = head, size, head.weight, head.bias
        self.gen = torch.Generator().manual_seed(1)

    def forward(self, h):
        z = self.head(h)
        if h.shape[0] > 1:
            z = z + (torch.rand(z.shape, generator=self.gen) * 2 - 1) * self.size
        return z


def noisy_run(ctx, traces, margin):
    wrong = rechecks = rows = 0
    for reqs, pressure, oracle in traces:
        eng = E.OptimizedEngine(ctx, fast_head=1)
        assert eng.fast.fast_head, eng.counters
        eng.fast.lm_head = NoisyHead(eng.fast.lm_head, NOISE)
        eng.fast.head_margin = margin
        got = replay(Guard(eng), reqs, pressure=pressure)["token_ids"]
        wrong += sum(got[r["request_id"]] != oracle[r["request_id"]] for r in reqs)
        rows += eng.counters["head_rows"]
        rechecks += eng.counters["head_rechecks"]
    return wrong, rows, rechecks


def test_quick_head():
    ctx, rng, traces = tiny_context(4), random.Random(4), []
    for t in range(8):
        reqs = make_trace(rng, pressure=t % 2 == 1)
        traces.append((reqs, t % 2 == 1, oracle_for(ctx.target, ctx.device, reqs)))
    n = sum(len(t[0]) for t in traces)
    wrong, rows, re = noisy_run(ctx, traces, MARGIN)
    print(f"quick head with noisy scores: {n - wrong}/{n} requests exact, {re} of {rows} rows recomputed alone")
    assert wrong == 0 and 0 < re < rows
    wrong0, _, _ = noisy_run(ctx, traces, 0.0)
    print(f"same noise without the safety margin: {wrong0}/{n} requests wrong (must be more than 0)")
    assert wrong0 > 0


def test_exact_tie():
    """two equal best scores: the lowest id must win, as in the oracle"""
    ctx = tiny_context(6)
    fast = E.FastQwen(ctx.target)
    fast.fast_head = True

    class Tie(torch.nn.Module):
        def forward(self, h):
            z = torch.zeros(h.shape[0], 1, 500)
            z[:, :, 77] = z[:, :, 311] = 5.0
            return z
    fast.lm_head = Tie()
    with torch.inference_mode():
        assert fast._head_quick(torch.randn(4, 1, 64)) == [77] * 4 and fast.head_rechecks == 4
    print("exact tie: lowest id wins")


def test_slices():
    for kb in (16, 24):
        ctx = tiny_context(12)
        a, b = E.FastQwen(ctx.target), E.FastQwen(ctx.target)
        b.slice_kb, b.slice_min_rows = kb, 2
        parts = len(b._weight_slices(b.layers[0].gate, 4))
        assert parts > 1 and len(a._weight_slices(a.layers[0].gate, 4)) == 1
        rng = random.Random(3)
        same, worst = True, 0.0
        for B in range(2, 9):
            lens = [rng.randrange(1, 60) for _ in range(B)]
            prompts = [[rng.randrange(1, 500) for _ in range(L)] for L in lens]
            toks = [rng.randrange(1, 500) for _ in range(B)]
            out = []
            for f in (a, b):
                kvs = [f.new_kv(L + 2) for L in lens]
                for kv, p in zip(kvs, prompts):
                    f.prefill(kv, p, 0, need_logits=False)
                _, z = f.decode(kvs, toks, lens, return_logits=True)
                out.append((z, [kv.buf[..., :L + 1, :] for kv, L in zip(kvs, lens)]))
            same &= torch.equal(out[0][0], out[1][0]) and all(map(torch.equal, out[0][1], out[1][1]))
            worst = max(worst, float((out[0][0] - out[1][0]).abs().max()))
        print(f"weight slices of {kb} KiB ({parts} per gate matrix): "
              + ("bit-identical" if same else f"largest difference {worst:.1e}"))
        assert worst < 1e-5


def test_fallback():
    """if slices or batching are not exact on this machine, the engine must notice"""
    ctx = tiny_context(21)
    real = E.verify_exact_batching
    try:
        E.verify_exact_batching = lambda f, *a, **k: "batch 4, row 0 differs" if f.slice_kb else None
        eng = E.OptimizedEngine(ctx, slice_kb=16)
        assert eng.fast.slice_kb == 0 and eng.decode_mode == "exact" and eng.exact_status == "verified"
        E._WARM.clear()
        E.verify_exact_batching = lambda f, *a, **k: "batch 2, row 1 differs"
        eng = E.OptimizedEngine(ctx, slice_kb=16, fast_head=1)
        assert eng.decode_mode == "single" and eng.exact_status.startswith("failed")
    finally:
        E.verify_exact_batching = real
        E._WARM.clear()
    print("fallback: slices off first, then one request per pass")


if __name__ == "__main__":
    test_quick_head()
    test_exact_tie()
    test_slices()
    test_fallback()
    print("ALL OK")
