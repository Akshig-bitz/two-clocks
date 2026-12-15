"""Can several 1-row matrix products be computed in one GPU call with exactly the numbers of a
lone row (what the oracle computes)?   python tests/exact_batching.py   (T4)"""
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_practice import ensure_inputs, load_context     # noqa: E402

ctx = load_context()
model, dev = ctx.target, ctx.device
inputs = ensure_inputs("public-inputs.json")
prompts = [r["prompt_ids"] for r in inputs["pressure"] + inputs["burst"]][:8]
B = 8


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def ms(fn, reps=20):
    fn()
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


with torch.inference_mode():
    hs = [model(input_ids=torch.tensor([p[:200]], device=dev), output_hidden_states=True).hidden_states
          for p in prompts]
    L = model.model.layers[0]
    x_attn = L.input_layernorm(torch.cat([h[0][:, -1:, :] for h in hs], 0))
    x_mlp = L.post_attention_layernorm(torch.cat([h[1][:, -1:, :] for h in hs], 0))
    act = L.mlp.act_fn(L.mlp.gate_proj(x_mlp)) * L.mlp.up_proj(x_mlp)
    x_head = model.model.norm(torch.cat([h[-1][:, -1:, :] for h in hs], 0))
    cases = [("q_proj", L.self_attn.q_proj, x_attn), ("o_proj", L.self_attn.o_proj, x_attn),
             ("gate_proj", L.mlp.gate_proj, x_mlp), ("down_proj", L.mlp.down_proj, act),
             ("lm_head", model.lm_head, x_head)]

    def bmm_rows(mod, x):
        """B independent 1-row products in one call (weight shared, not copied)."""
        wt = mod.weight.t().unsqueeze(0).expand(x.shape[0], -1, -1)
        if mod.bias is not None:
            return torch.baddbmm(mod.bias.view(1, 1, -1).expand(x.shape[0], 1, -1), x, wt)
        return torch.bmm(x, wt)

    print(f"{'op':<10} {'batched linear':>16} {'bmm of rows':>14} | ms: rows one by one / linear / bmm")
    verdict = True
    for name, mod, x in cases:
        ref = torch.cat([mod(x[i:i + 1]) for i in range(B)])
        lin = mod(x)
        bm = bmm_rows(mod, x)
        same_lin = torch.equal(lin, ref)
        same_bmm = torch.equal(bm, ref)
        verdict &= same_bmm
        t_ref = ms(lambda: [mod(x[i:i + 1]) for i in range(B)])
        t_lin = ms(lambda: mod(x))
        t_bmm = ms(lambda: bmm_rows(mod, x))
        print(f"{name:<10} {'EXACT' if same_lin else 'differs':>16} {'EXACT' if same_bmm else 'differs':>14} | "
              f"{t_ref:7.3f} / {t_lin:7.3f} / {t_bmm:7.3f}", flush=True)

    print("\n== does recording one operation as a CUDA graph change its numbers? ==")
    if dev == "cuda":
        x1 = x_attn[:1].clone()
        for name, mod, _ in cases[:3]:
            xin = (x_attn if name != "gate_proj" else x_mlp)[:1].clone()
            eager = mod(xin)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                mod(xin)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = mod(xin)
            g.replay()
            sync()
            print(f"  {name:<10} graph replay {'EXACT' if torch.equal(out, eager) else 'differs'}")
    print("\nVERDICT:", "bmm of rows is exact for every op" if verdict else "bmm of rows is NOT exact")
