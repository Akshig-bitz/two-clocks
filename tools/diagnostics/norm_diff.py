"""Which non-matrix steps differ when B rows are processed together (RMSNorm, activation, rotary,
attention)?  This found that RMSNorm differs for 4+ rows, hence the groups of at most 3.
Usage (Colab T4, repo root):  python tools/diagnostics/norm_diff.py"""
import sys, random
from collections import Counter
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine import FastQwen
from run_practice import load_context

ctx = load_context()
m = ctx.target
fast = FastQwen(m)
dev = fast.device
rng = random.Random(5)
V = m.config.vocab_size
LO, HI = min(1000, V // 4), V - min(1000, V // 4)
diff = Counter()
with torch.inference_mode():
    for trial in range(3):
        lens = [rng.randrange(20, 400) for _ in range(8)]
        toks = [rng.randrange(LO, HI) for _ in range(8)]
        recs = []
        for i in range(8):
            kv = fast.new_kv(lens[i] + 2)
            fast.prefill(kv, [rng.randrange(LO, HI) for _ in range(lens[i])], 0, need_logits=False)
            x, cos, sin = fast._embed_rope(torch.tensor([[toks[i]]], device=dev), torch.tensor([[lens[i]]], device=dev))
            per = []
            for li, layer in enumerate(m.model.layers):
                at = layer.self_attn
                q, k, v = fast._pre(li, x, cos, sin)
                K, V_ = kv.append(li, k, v, lens[i])
                a = fast._sdpa(q, K, V_, lens[i])
                x1 = x + at.o_proj(a.transpose(1, 2).contiguous().reshape(1, 1, -1).contiguous())
                g = layer.mlp.gate_proj(layer.post_attention_layernorm(x1))
                per.append(dict(x=x, x1=x1, g=g, cos=cos, sin=sin, q=q, k=k, v=v, a=a,
                                K=K.clone(), V=V_.clone(), past=lens[i]))
                x = x1 + layer.mlp(layer.post_attention_layernorm(x1))
            per.append(dict(x=x))
            recs.append(per)
        for B in range(2, 9):
            for li, layer in enumerate(m.model.layers):
                st = lambda key: torch.cat([recs[i][li][key] for i in range(B)], 0)   # noqa: E731
                for name, fn, key in [("input_norm", layer.input_layernorm, "x"),
                                      ("post_attn_norm", layer.post_attention_layernorm, "x1"),
                                      ("act_fn", layer.mlp.act_fn, "g")]:
                    xb = st(key)
                    if not torch.equal(fn(xb), torch.cat([fn(xb[i:i + 1]) for i in range(B)], 0)):
                        diff[(name, B)] += 1
                h = layer.input_layernorm(st("x"))
                rot = lambda q, c, s: q * c + torch.roll(q, fast.D // 2, -1) * s      # as in FastQwen._pre  # noqa: E731
                qb = (h.new_zeros(B, 1, fast.H, fast.D) + 1) * h[:, :, :1].unsqueeze(2)
                cb, sb = st("cos"), st("sin")
                rb = rot(qb, cb, sb)
                rs = torch.cat([rot(qb[i:i+1], cb[i:i+1], sb[i:i+1]) for i in range(B)], 0)
                if not torch.equal(rb, rs):
                    diff[("rope", B)] += 1
                qb2, kb2, vb2 = fast._pre(li, st("x"), cb, sb, exact=True)
                for i in range(B):
                    r = recs[i][li]
                    if not torch.equal(qb2[i:i+1], r["q"]):
                        diff[("pre: q", B)] += 1
                    if not (torch.equal(kb2[i:i+1], r["k"]) and torch.equal(vb2[i:i+1], r["v"])):
                        diff[("pre: k,v", B)] += 1
                    if not torch.equal(fast._sdpa(qb2[i:i+1], r["K"], r["V"], r["past"]), r["a"]):
                        diff[("attention", B)] += 1
            xb = torch.cat([recs[i][-1]["x"] for i in range(B)], 0)
            if not torch.equal(fast.norm(xb), torch.cat([fast.norm(xb[i:i + 1]) for i in range(B)], 0)):
                diff[("final_norm", B)] += 1
print("differences, batched vs one row at a time (layers x trials; final_norm out of 3):")
print(f"{'step':<16}" + "".join(f"B={B:<5}" for B in range(2, 9)))
print("(pre: q / pre: k,v / attention count rows: out of B x layers x trials)")
for n in ["input_norm", "post_attn_norm", "act_fn", "rope", "final_norm", "pre: q", "pre: k,v", "attention"]:
    print(f"{n:<16}" + "".join(f"{diff[(n, B)]:<7}" for B in range(2, 9)))
