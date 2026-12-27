"""Where does one exact decode pass spend its time on the T4, and which shortcuts keep every bit?

    python tools/diagnostics/decode_costs.py            (repo root, T4; about 4 minutes)

1. Each large matrix with 8 requests: one row at a time / exact batch / ordinary batch.
2. The exact batch with the weight matrix cut into slices: still exact?  faster?
3. The vocabulary projection: how far are ordinary batched scores from the exact ones, and how
   often is the best token too close to call?
4. The whole decode pass for 1-8 requests with each setting (after the engine's own self-check).
Writes results/decode_costs.json.
"""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine import FastQwen, verify_exact_batching               # noqa: E402
from run_practice import ensure_inputs, load_context             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kb", default="3584,3072,2560,2048,1536,1024")
ap.add_argument("--reps", type=int, default=9)
ap.add_argument("--out", default=str(ROOT / "results" / "decode_costs.json"))
args = ap.parse_args()
KBS = [int(k) for k in args.kb.split(",")]

ctx = load_context()
m, dev = ctx.target, ctx.device
inputs = ensure_inputs(str(ROOT / "public-inputs.json"))
seen, prompts = set(), []
for r in inputs["burst"] + inputs["pressure"]:                   # 8 different public prompts
    if tuple(r["prompt_ids"][:64]) not in seen and len(prompts) < 8:
        seen.add(tuple(r["prompt_ids"][:64]))
        prompts.append(r["prompt_ids"][:200])
while len(prompts) < 8:
    prompts.append(prompts[len(prompts) % len(seen)][:-1 - len(prompts)])
fast = FastQwen(m)
nl = fast.n_layers
report = dict(gpu=torch.cuda.get_device_name(0) if dev == "cuda" else dev, kb=KBS)


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def ms(fn, reps=args.reps):
    """median time of fn(), including waiting for the GPU"""
    fn()
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def setting(kb=0, min_out=64, head=False, min_rows=2):
    fast.slice_kb, fast.slice_min_out, fast.fast_head, fast.slice_min_rows = kb, min_out, head, min_rows


with torch.inference_mode():
    hs = [m(input_ids=torch.tensor([p], device=dev), output_hidden_states=True).hidden_states for p in prompts]

    def rows(li, back):
        """hidden states entering layer li, one row per prompt, `back` tokens from the end"""
        return torch.cat([h[li][:, -back:, :][:, :1, :] for h in hs], 0)

    def cases(li, back):
        L = m.model.layers[li]
        h1 = L.input_layernorm(rows(li, back))
        h2 = L.post_attention_layernorm(rows(li, back))
        act = L.mlp.act_fn(L.mlp.gate_proj(h2)) * L.mlp.up_proj(h2)
        W = fast.layers[li]                              # (weight, bias) of each matrix
        return dict(q=(W.q, h1), o=(W.o, h1), gate=(W.gate, h2), up=(W.up, h2), down=(W.down, act))

    # ---- 1 + 2: the five large matrices
    print("== 8 requests, ms per matrix (mean over 8 layers).  * = not identical to one row at a time ==")
    test_sets = [cases(li, back) for li in sorted({0, nl // 2, nl - 1}) for back in (1, 2, 3, 4)]
    refs = [{k: torch.cat([F.linear(x[i:i + 1], *lin) for i in range(8)]) for k, (lin, x) in c.items()} for c in test_sets]
    timed = [cases(li, 1) for li in range(min(8, nl))]
    head = f"{'matrix':<7}{'one by one':>11}{'ordinary':>10}{'exact':>8}" + "".join(f"{f'{k} KB':>9}" for k in KBS)
    print(head)
    ops = {}
    for k in ("q", "o", "gate", "up", "down"):
        row = dict(one_by_one=ms(lambda: [F.linear(c[k][1][i:i + 1], *c[k][0]) for c in timed for i in range(8)]) / len(timed),
                   ordinary=ms(lambda: [F.linear(c[k][1], *c[k][0]) for c in timed]) / len(timed), slices={})
        for kb in [0] + KBS:
            setting(kb)
            same = all(torch.equal(fast._lin(c[k][0], c[k][1][:B], True), ref[k][:B])
                       for c, ref in zip(test_sets, refs) for B in range(2, 9))
            t = ms(lambda: [fast._lin(c[k][0], c[k][1], True) for c in timed]) / len(timed)
            n = fast._weight_slices(timed[0][k][0], 8)[0][0].shape[-1]
            row["slices"][kb] = dict(ms=t, exact=same, outputs_per_slice=n)
        ops[k] = row
        cell = lambda kb: f"{row['slices'][kb]['ms']:.3f}" + (" " if row["slices"][kb]["exact"] else "*")   # noqa: E731
        print(f"{k:<7}{row['one_by_one']:>11.3f}{row['ordinary']:>10.3f}{cell(0):>8}"
              + "".join(f"{cell(kb):>9}" for kb in KBS), flush=True)
    report["ops_ms_8_rows"] = ops

    # ---- 3: vocabulary projection
    setting()
    last = []                                                    # states after the last layer, 24 per prompt
    for p in prompts:
        job = fast.start_prefill(p[:128], 0)
        fast.run_layers(fast.new_kv(128), job, nl)
        last.append(job.x[0, -24:].unsqueeze(1))
    x_last = torch.stack(last, 1).flatten(0, 1)                  # 192 rows, neighbours from different prompts
    h, h8 = fast.norm(x_last), x_last[-8:]
    one = torch.cat([m.lm_head(h[i:i + 1]) for i in range(h.shape[0])], 0)[:, 0].float()
    err, flips = 0.0, 0
    for g in range(0, h.shape[0], 8):
        z = m.lm_head(h[g:g + 8])[:, 0].float()
        err = max(err, float((z - one[g:g + 8]).abs().max()))
        flips += int((z.argmax(-1) != one[g:g + 8].argmax(-1)).sum())
    top = one.topk(2, -1).values
    lead = (top[:, 0] - top[:, 1]).tolist()
    report["lm_head"] = dict(
        rows=h.shape[0], largest_difference=err, best_token_changed=flips,
        lead_below={str(x): sum(v < x for v in lead) / len(lead) for x in (0.05, 0.1, 0.25, 0.5)},
        one_by_one_ms=ms(lambda: fast._head(h8, True)), quick_ms=ms(lambda: fast._head_quick(h8)),
        ordinary_ms=ms(lambda: fast._head(h8, False)))
    r = report["lm_head"]
    print(f"\n== vocabulary projection, 8 requests ==\n  one by one {r['one_by_one_ms']:.2f} ms, "
          f"quick with check {r['quick_ms']:.2f} ms, ordinary batch {r['ordinary_ms']:.2f} ms")
    print(f"  largest score difference batched vs one row: {err:.4f} on {len(lead)} rows, best token changed {flips} times")
    print("  share of rows whose best token leads by less than: "
          + ", ".join(f"{k}: {v:.1%}" for k, v in r["lead_below"].items()), flush=True)

    # ---- 4: whole decode pass
    rng = random.Random(3)
    lens = [rng.randrange(150, 700) for _ in range(8)]
    kvs = []
    for n in lens:
        kv = fast.new_kv(n + 2)
        fast.prefill(kv, [rng.randrange(1000 % fast.embed.weight.shape[0], fast.embed.weight.shape[0]) for _ in range(min(n, 128))],
                     0, need_logits=False)
        kv.buf[..., min(n, 128):, :] = 0.0
        kvs.append(kv)
    mark = [0.0]
    for name in ("_head", "_head_quick"):                        # note when all layers have been launched
        def wrap(*a, _f=getattr(fast, name), **k):
            mark[0] = time.perf_counter()
            return _f(*a, **k)
        setattr(fast, name, wrap)

    def pass_ms(B):
        tot, lau = [], []
        for i in range(args.reps + 1):
            sync()
            t0 = time.perf_counter()
            fast.decode(kvs[:B], [17] * B, lens[:B])
            tot.append((time.perf_counter() - t0) * 1e3)
            lau.append((mark[0] - t0) * 1e3)
        return statistics.median(tot[1:]), statistics.median(lau[1:])

    print("\n== whole decode pass, ms (in brackets: when the CPU had launched all layers) ==")
    print(f"{'setting':<30}" + "".join(f"{f'{B} req':>12}" for B in range(1, 9)) + "   self-check")
    configs = [("now", dict()), ("quick head", dict(head=True))]
    for kb in KBS:
        for mo in (64, 256):
            if any(v["slices"][kb]["exact"] for v in ops.values()):
                configs.append((f"quick head, {kb} KB" + ("" if mo == 64 else ", not down"), dict(kb=kb, min_out=mo, head=True)))
    passes = []
    for name, cfg in configs:
        setting(**cfg)
        problem = verify_exact_batching(fast, 8, random.Random(99), rounds=1 if cfg.get("kb") else 2)
        res = [pass_ms(B) for B in range(1, 9)]
        passes.append(dict(name=name, **cfg, problem=problem, total_ms=[a for a, _ in res], launch_ms=[b for _, b in res]))
        print(f"{name:<30}" + "".join(f"{f'{a:.1f} ({b:.0f})':>12}" for a, b in res) + f"   {problem or 'exact'}", flush=True)
    report["decode_pass"] = passes

ok = [p for p in passes if not p["problem"]]
score = lambda p: sum(p["total_ms"][3:])                         # 4-8 requests matter most    # noqa: E731
best = min(ok, key=score) if ok else None
ref = next(p for p in passes if p["name"] == "quick head")
if best and best.get("kb"):
    faster = [B for B in range(2, 9) if best["total_ms"][B - 1] < ref["total_ms"][B - 1] - 0.5]
    first = next((B for B in range(2, 9) if all(b in faster for b in range(B, 9))), 9)
    best = dict(best, min_rows=first)
    opts = f"fast_head=1+slice_kb={best['kb']}+slice_min_rows={first}+slice_min_out={best['min_out']}" if first < 9 else "fast_head=1"
elif best and best.get("head"):
    opts = "fast_head=1"
else:
    opts = "fast_head=0"
report["best"] = dict(options=opts, setting=best)
print("\nBEST:", opts)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(report, indent=1))
print("wrote", args.out)
