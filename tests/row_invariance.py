"""Which matrix operations give different last-digit results for a row inside a batch of B
than for the same row alone?   python tests/row_invariance.py   (T4)"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import FastQwen                              # noqa: E402
from run_practice import ensure_inputs, load_context     # noqa: E402

ctx = load_context()
model, fast = ctx.target, FastQwen(ctx.target)
inputs = ensure_inputs("public-inputs.json")
prompts = [r["prompt_ids"] for r in inputs["pressure"] + inputs["burst"]][:8]

with torch.inference_mode():
    # real activations: hidden states of 8 prompts at every layer, one row per prompt
    hs = [model(input_ids=torch.tensor([p[:200]], device="cuda"), output_hidden_states=True).hidden_states
          for p in prompts]
    rows = lambda li: torch.cat([h[li][:, -1:, :] for h in hs], 0)        # noqa: E731  [8, 1, hidden]

    def compare(name, fn, x):
        """x: [8, 1, d]. returns {B: rows that differ} comparing fn(x[:B]) with fn(row alone)."""
        out = {}
        for B in range(2, 9):
            yb = fn(x[:B])
            bad = sum(not torch.equal(yb[i:i + 1], fn(x[i:i + 1])) for i in range(B))
            if bad:
                out[B] = bad
        print(f"  {name:<12} rows differing by batch size: {out if out else 'none'}", flush=True)
        return out

    print("== single matrix operations (real activations) ==")
    any_inner = False
    nl = len(model.model.layers)
    for li in sorted({0, nl // 2, nl - 1}):
        L = model.model.layers[li]
        h = L.input_layernorm(rows(li))
        print(f" layer {li}")
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            any_inner |= bool(compare(nm, getattr(L.self_attn, nm), h))
        h2 = L.post_attention_layernorm(rows(li))
        any_inner |= bool(compare("gate_proj", L.mlp.gate_proj, h2))
        any_inner |= bool(compare("up_proj", L.mlp.up_proj, h2))
        act = L.mlp.act_fn(L.mlp.gate_proj(h2)) * L.mlp.up_proj(h2)
        any_inner |= bool(compare("down_proj", L.mlp.down_proj, act))
    print(" head")
    head = compare("lm_head", model.lm_head, model.model.norm(rows(nl)))

    print("\n== end to end: one decode step, batch of 8 vs each request alone ==")
    kvs, lens = [], []
    for p in prompts:
        kv = fast.new_kv(len(p[:300]) + 4)
        fast.prefill(kv, p[:300], 0, need_logits=False)
        kvs.append(kv)
        lens.append(len(p[:300]))

    def clone(kv):
        c = fast.new_kv(kv.cap)
        c.buf.copy_(kv.buf)
        return c

    toks = [p[300] if len(p) > 300 else 17 for p in prompts]
    batch_kv = [clone(k) for k in kvs]
    _, lb = fast.decode(batch_kv, toks, lens, return_logits=True)
    kv_diff = logit_diff = 0
    max_abs = 0.0
    for i in range(8):
        one = clone(kvs[i])
        _, l1 = fast.decode([one], [toks[i]], [lens[i]], return_logits=True)
        logit_diff += not torch.equal(lb[i:i + 1], l1)
        max_abs = max(max_abs, float((lb[i].float() - l1[0].float()).abs().max()))
        kv_diff += not torch.equal(batch_kv[i].buf, one.buf)
    print(f"  requests whose logits differ: {logit_diff}/8   (max |difference| {max_abs:.4g})")
    print(f"  requests whose stored K/V differ: {kv_diff}/8")
    print("\nVERDICT:", "only the lm_head differs" if (head and not any_inner) else
          "layers inside the model differ" if any_inner else "no differences seen in this sample")
