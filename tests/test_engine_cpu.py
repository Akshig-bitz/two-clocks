"""CPU tests for engine.py on a tiny random Qwen2:   python tests/test_engine_cpu.py"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_tiny_cpu import rand_req, tiny_context          # noqa: E402
from baseline import BaselineEngine                              # noqa: E402
from engine import FastQwen, OptimizedEngine                     # noqa: E402
from oracle import oracle_for                                    # noqa: E402
from replay import metrics, replay                               # noqa: E402
from transformers import DynamicCache                            # noqa: E402


def test_fast_matches_hf(dtype):
    ctx = tiny_context(3)
    model = ctx.target.to(dtype)
    fast = FastQwen(model)
    rng = random.Random(0)
    worst = 0.0
    for plen, chunk in [(1, 128), (7, 128), (40, 16), (200, 128), (257, 128)]:
        prompt = [rng.randrange(1, 500) for _ in range(plen)]
        cache, kv, pos = DynamicCache(), fast.new_kv(plen + 8), 0
        while pos < plen:
            piece = prompt[pos:pos + chunk]
            ref = model(input_ids=torch.tensor([piece]), past_key_values=cache, use_cache=True).logits[0, -1]
            got = fast.prefill(kv, piece, pos, need_logits=True)
            worst = max(worst, float((ref.float() - got.float()).abs().max()))
            pos += len(piece)
        tok = int(torch.argmax(ref))
        for step in range(5):                               # decode steps
            ref = model(input_ids=torch.tensor([[tok]]), past_key_values=cache, use_cache=True).logits[0, -1]
            g = fast.decode([kv], [tok], [plen + step])
            assert int(g[0]) == int(torch.argmax(ref))
            tok = int(g[0])
    print(f"FastQwen vs HF ({dtype}) max |logit diff| = {worst:.2e}")
    assert worst < (1e-4 if dtype == torch.float32 else 0.1)
    return worst


def test_engines_exact():
    ctx = tiny_context(0)
    rng = random.Random(7)
    lens = [1, 5, 127, 128, 129, 300, 17, 260, 64, 200, 33, 3, 400, 90]
    arr = [0, 0, 5, 10, 10, 30, 40, 40, 80, 80, 80, 120, 120, 125]
    reqs = [rand_req(f"b{i}", arr[i], lens[i], 1 + (i * 5) % 11, rng) for i in range(len(lens))]
    reqs.append(dict(reqs[5], request_id="dup", arrival_ms=50))
    oracle = oracle_for(ctx.target, ctx.device, reqs)
    for name, make in [("optimized(exact)", lambda: OptimizedEngine(ctx)),
                       ("plain batched", lambda: OptimizedEngine(ctx, "batched")),
                       ("ablation(single)", lambda: OptimizedEngine(ctx, "single")),
                       ("one layer per step", lambda: OptimizedEngine(ctx, gap_factor=0, idle_ms=0)),
                       ("big budget", lambda: OptimizedEngine(ctx, gap_factor=50, idle_ms=1e6))]:
        eng = make()
        trial = replay(eng, reqs)
        m = metrics(trial, reqs, oracle, pressure=False)
        print(name, {k: round(v, 2) for k, v in m.items()}, eng.counters)
        assert m["exact_fraction"] == 1.0, name


def test_pressure():
    ctx = tiny_context(1)
    rng = random.Random(2)
    reqs = [dict(rand_req(f"s{i}", 0, 20, 14, rng), steady=True) for i in range(4)]
    reqs += [rand_req(f"p{i}", off, 300, 5, rng) for i, off in enumerate([0, 0, 40, 40, 100, 100, 160, 160])]
    oracle = oracle_for(ctx.target, ctx.device, reqs)
    for variant in ("exact", "single"):
        eng = OptimizedEngine(ctx, variant)
        m = metrics(replay(eng, reqs, pressure=True), reqs, oracle, pressure=True)
        print("pressure", variant, {k: round(v, 2) for k, v in m.items()})
        assert m["exact_fraction"] == 1.0


def test_prefix_cache():
    """repeated prompts, shared prefixes, near matches, >8 requests; chunk=64 to exercise blocks."""
    ctx = tiny_context(5)
    rng = random.Random(11)
    P = [rng.randrange(1, 500) for _ in range(200)]
    def mk(rid, arr, prompt, n):
        return dict(request_id=rid, arrival_ms=arr, prompt_ids=list(prompt), output_tokens=n)
    reqs = [mk("r0", 0, P, 6), mk("r1", 0, P, 4),                        # identical, simultaneous
            mk("r2", 60, P, 5),                                          # identical, later
            mk("r3", 60, P[:130] + [rng.randrange(1, 500) for _ in range(90)], 5),   # shares 2 blocks
            mk("r4", 61, [(P[0] + 1) % 500 or 1] + P[1:], 3),            # near match (differs at 0)
            mk("r5", 62, P[:128], 4),                                    # exact block multiple
            mk("r6", 63, P[:128], 1),                                    # identical to r5, 1 output
            mk("r7", 64, P[:64], 3), mk("r8", 64, P[:65], 3), mk("r9", 65, P, 2),
            mk("r10", 66, P[:192], 3), mk("r11", 66, P[:192] + [7], 3)]
    oracle = oracle_for(ctx.target, ctx.device, reqs, chunk=64)
    for opts in (dict(), dict(decode_mode="single"), dict(prefix_cache=0)):
        eng = OptimizedEngine(ctx, chunk=64, **opts)
        trial = replay(eng, reqs)
        m = metrics(trial, reqs, oracle, pressure=False)
        c = eng.counters
        print("prefix test", opts, "exact", m["exact_fraction"], "hits", c["prefix_hits"], c["full_hits"],
              "reused", c["reused_tokens"], "chunks", c["prefill_chunks"])
        assert m["exact_fraction"] == 1.0, opts
        if not opts.get("prefix_cache", 1) == 0:
            assert c["full_hits"] >= 3 and c["prefix_hits"] >= 2 and c["reused_tokens"] > 300, c


def test_layer_split_identical():
    """running a chunk in pieces of k layers gives bit-identical KV and logits."""
    import torch
    from engine import FastQwen
    ctx = tiny_context(9)
    fast = FastQwen(ctx.target)
    rng = random.Random(4)
    prompt = [rng.randrange(1, 500) for _ in range(300)]
    ref_kv, ref = fast.new_kv(300), None
    for s0 in range(0, 300, 128):
        ref = fast.prefill(ref_kv, prompt[s0:s0 + 128], s0, need_logits=True)
    for k in (1, 2, 3):
        kv = fast.new_kv(300)
        for s0 in range(0, 300, 128):
            job = fast.start_prefill(prompt[s0:s0 + 128], s0)
            while job.layer < fast.n_layers:
                fast.run_layers(kv, job, k)
        got = fast.finish_prefill(job)
        assert torch.equal(got, ref), k
        assert torch.equal(kv.buf, ref_kv.buf)
    print("layer-split prefill is bit-identical for k = 1, 2, 3")


def test_exact_batching_bitwise():
    """exact batched decode == each request alone, bit for bit (logits and K/V) where the
    hardware allows it (float32 on CPU; float16 on the T4); otherwise the engine must notice
    and fall back to one request per pass."""
    from engine import FastQwen, verify_exact_batching, _WARM
    for dtype in (torch.float32, torch.float16):
        ctx = tiny_context(12)
        ctx.target.to(dtype)
        problem = verify_exact_batching(FastQwen(ctx.target), 8, random.Random(5))
        print(f"exact batching self-check ({dtype}):", problem or "verified")
        if dtype == torch.float32:
            assert problem is None, problem
        else:
            eng = OptimizedEngine(ctx)                       # same check inside warm_up
            assert eng.decode_mode == ("exact" if eng.exact_status == "verified" else "single"), eng.exact_status
            print("  engine decode mode:", eng.decode_mode, "|", eng.exact_status)


def test_warm_and_trace():
    from engine import _WARM
    ctx = tiny_context(0)
    eng = OptimizedEngine(ctx)
    assert set(eng.decode_ms) == set(range(1, 9)) and _WARM and eng.decode_mode == "exact", eng.exact_status
    rng = random.Random(3)
    reqs = [rand_req(f"t{i}", 0, 200, 4, rng) for i in range(3)]
    replay(eng, reqs)
    assert eng.trace and all(len(row) == 6 for row in eng.trace)
    print("warm-up costs", {b: round(v, 2) for b, v in eng.decode_ms.items()}, "trace rows", len(eng.trace))


if __name__ == "__main__":
    test_fast_matches_hf(torch.float32)
    test_fast_matches_hf(torch.float16)
    test_engines_exact()
    test_pressure()
    test_prefix_cache()
    test_layer_split_identical()
    test_exact_batching_bitwise()
    test_warm_and_trace()
    print("ALL OK")
