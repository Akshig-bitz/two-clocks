"""Per-operation exactness on the T4: for every linear layer, is a batch of B=2..8 rows computed
as 1-row products (bmm) bit-identical to each row alone?  Then a full exact decode, batched vs alone.
Usage (Colab T4, repo root):  python tools/diagnostics/eb_all.py"""
import json, sys, random
import torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine import FastQwen
from run_practice import ensure_inputs, load_context

ctx = load_context()
m, dev = ctx.target, ctx.device
inp = ensure_inputs(ROOT / "public-inputs.json")
prompts = [r["prompt_ids"] for r in inp["burst"] + inp["pressure"]][:8]

def bmm_rows(mod, x):
    wt = mod.weight.t().unsqueeze(0).expand(x.shape[0], -1, -1)
    if mod.bias is not None:
        return torch.baddbmm(mod.bias.view(1, 1, -1).expand(x.shape[0], 1, -1), x, wt)
    return torch.bmm(x, wt)

with torch.inference_mode():
    hs = [m(input_ids=torch.tensor([p[:200]], device=dev), output_hidden_states=True).hidden_states for p in prompts]
    print("== each matrix step: is a batch of B one-row products exact? ==")
    print(f"{'layer/step':<16}" + "".join(f"B={B:<5}" for B in range(2, 9)))
    bad_B = set()
    nl = len(m.model.layers)
    for li in sorted({0, nl // 2, nl - 1}):
        L = m.model.layers[li]
        rows = torch.cat([h[li][:, -1:, :] for h in hs], 0)
        h1 = L.input_layernorm(rows)
        h2 = L.post_attention_layernorm(rows)
        act = L.mlp.act_fn(L.mlp.gate_proj(h2)) * L.mlp.up_proj(h2)
        cases = [("q_proj", L.self_attn.q_proj, h1), ("k_proj", L.self_attn.k_proj, h1),
                 ("v_proj", L.self_attn.v_proj, h1), ("o_proj", L.self_attn.o_proj, h1),
                 ("gate_proj", L.mlp.gate_proj, h2), ("up_proj", L.mlp.up_proj, h2),
                 ("down_proj", L.mlp.down_proj, act)]
        for name, mod, x in cases:
            cells = []
            for B in range(2, 9):
                ref = torch.cat([mod(x[i:i + 1]) for i in range(B)])
                ok = torch.equal(bmm_rows(mod, x[:B]), ref)
                if not ok:
                    bad_B.add(B)
                cells.append("ok    " if ok else "DIFF  ")
            print(f"{f'L{li} {name}':<16}" + "".join(cells))

    print("\n== rotary positions for B rows vs one row ==")
    x = torch.zeros(8, 1, m.config.hidden_size, device=dev, dtype=torch.float16)
    pos = torch.tensor([[17], [130], [255], [256], [400], [511], [700], [833]], device=dev)
    cb, sb = m.model.rotary_emb(x, pos)
    same = all(torch.equal(cb[i:i+1], m.model.rotary_emb(x[i:i+1], pos[i:i+1])[0]) and
               torch.equal(sb[i:i+1], m.model.rotary_emb(x[i:i+1], pos[i:i+1])[1]) for i in range(8))
    print("  rotary:", "ok" if same else "DIFF")

    print("\n== full decode step, exact-batched vs each request alone ==")
    fast = FastQwen(m)
    rng = random.Random(7)
    lens = [rng.randrange(20, 400) for _ in range(8)]
    base = []
    for L in lens:
        kv = fast.new_kv(L + 2)
        fast.prefill(kv, [rng.randrange(1000, 150000) for _ in range(L)], 0, need_logits=False)
        base.append(kv)
    def clone(kv):
        c = fast.new_kv(kv.cap); c.buf.copy_(kv.buf); return c
    line = ""
    for B in range(2, 9):
        toks = [rng.randrange(1000, 150000) for _ in range(B)]
        kb = [clone(base[i]) for i in range(B)]
        _, lb = fast.decode(kb, toks, lens[:B], exact=True, return_logits=True)
        ok = True
        for i in range(B):
            one = clone(base[i])
            _, l1 = fast.decode([one], [toks[i]], [lens[i]], exact=True, return_logits=True)
            ok &= torch.equal(lb[i:i+1], l1) and torch.equal(kb[i].buf, one.buf)
        line += f"B={B}:{'ok' if ok else 'DIFF'}  "
    print(" ", line)
    print("\nbatch sizes where some step differs:", sorted(bad_B) or "none")
