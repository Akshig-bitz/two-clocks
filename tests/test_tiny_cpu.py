"""CPU sanity tests on a tiny random Qwen2 (no download, no GPU).

    python tests/test_tiny_cpu.py
"""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import BaselineEngine                      # noqa: E402
from oracle import oracle_for                            # noqa: E402
from replay import metrics, p95, replay, warmup          # noqa: E402
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM  # noqa: E402


def tiny_context(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    model = Qwen2ForCausalLM(cfg).eval()
    return SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)


def rand_req(rid, arrival, plen, n, rng):
    return dict(request_id=rid, arrival_ms=arrival, output_tokens=n,
                prompt_ids=[rng.randrange(1, 500) for _ in range(plen)])


def test_canary():
    """Hand-checkable fixture from adapter-canary.json (ties, EOS in the middle)."""
    can = json.loads((Path(__file__).resolve().parents[1] / "adapter-canary.json").read_text())
    rows = torch.tensor(can["next_token_logits"], dtype=torch.float32)
    plen = len(can["request"]["prompt_ids"])

    class Fake:
        def __call__(self, input_ids, past_key_values, use_cache):
            seen = getattr(past_key_values, "_n", 0) + input_ids.shape[1]
            past_key_values._n = seen
            return SimpleNamespace(logits=rows[seen - plen].view(1, 1, -1))

    ctx = SimpleNamespace(target=Fake(), device="cpu", eos_id=can["eos_id"], max_active=8)
    got = []
    eng = BaselineEngine(ctx)
    r = can["request"]
    eng.step([r], lambda rid, t: got.append(t))
    while len(got) < r["output_tokens"]:
        eng.step([], lambda rid, t: got.append(t))
    assert got == can["expected_token_ids"], got
    print("canary ok", got)


def test_engine_matches_oracle():
    ctx = tiny_context()
    rng = random.Random(1)
    # burst-like: >8 requests, odd lengths, mixed budgets, irregular arrivals, repeated prompt
    lens = [1, 5, 127, 128, 129, 300, 17, 260, 64, 200, 33, 3]
    reqs = [rand_req(f"b{i}", [0, 0, 5, 10, 10, 30, 40, 40, 80, 80, 80, 120][i], lens[i], 1 + (i * 7) % 9, rng)
            for i in range(12)]
    reqs.append(dict(reqs[5], request_id="dup", arrival_ms=50))
    oracle = oracle_for(ctx.target, ctx.device, reqs)
    warmup(lambda: BaselineEngine(ctx))
    trial = replay(BaselineEngine(ctx), reqs)
    m = metrics(trial, reqs, oracle, pressure=False)
    assert m["exact_fraction"] == 1.0, m
    print("burst-like exact", {k: round(v, 2) for k, v in m.items()})


def test_pressure_trigger():
    ctx = tiny_context(1)
    rng = random.Random(2)
    reqs = [dict(rand_req(f"s{i}", 0, 20, 12, rng), steady=True) for i in range(4)]
    reqs += [rand_req(f"p{i}", off, 300, 4, rng) for i, off in enumerate([0, 0, 40, 40, 100, 100, 160, 160])]
    oracle = oracle_for(ctx.target, ctx.device, reqs)
    trial = replay(BaselineEngine(ctx), reqs, pressure=True)
    trig = trial["trigger_ms"]
    assert trig is not None
    # trigger = first time a steady stream commits its 4th token
    assert abs(trig - min(trial["commit_ms"][f"s{i}"][3] for i in range(4))) < 1e-9
    for i, off in enumerate([0, 0, 40, 40, 100, 100, 160, 160]):
        assert abs(trial["scheduled_arrival_ms"][f"p{i}"] - (trig + off)) < 1e-9
    m = metrics(trial, reqs, oracle, pressure=True)
    assert m["exact_fraction"] == 1.0 and "worst_gap_p95_ms" in m, m
    print("pressure exact", {k: round(v, 2) for k, v in m.items()})


def test_p95():
    assert p95(list(range(1, 13))) == 12            # n=12 -> 12th value
    assert p95([5, 1, 9, 3]) == 9                   # n=4  -> 4th value
    print("p95 ok")


if __name__ == "__main__":
    test_p95()
    test_canary()
    test_engine_matches_oracle()
    test_pressure_trigger()
    print("ALL OK")
