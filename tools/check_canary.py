"""Check the engine against the organisers' official Qwen canary (qwen-canary.json).

The canary is one prompt plus the 4 greedy tokens Qwen2.5-1.5B produced on a Colab T4.
We check three things:
  1. our oracle (batch 1, 128-token chunks) gives the same 4 tokens,
  2. each engine variant gives them when the canary runs alone,
  3. each engine variant gives them when the canary shares batches with other requests.
Run on a GPU runtime from the repo root:  python tools/check_canary.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oracle import reference_tokens  # noqa: E402
from replay import replay, warmup  # noqa: E402
from run_practice import TARGET_REVISION, factory_for, load_context  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canary", default=str(ROOT / "qwen-canary.json"))
    ap.add_argument("--variants", default="baseline,optimized,ablation")
    ap.add_argument("--out", default=str(ROOT / "results" / "canary.json"))
    args = ap.parse_args()

    can = json.loads(Path(args.canary).read_text())
    req, want = can["request"], can["expected_token_ids"]
    if can.get("revision") != TARGET_REVISION:
        print("WARNING: canary revision differs from the engine's target revision")

    ctx = load_context()
    report = dict(expected=want, gpu=can.get("gpu"), results={})

    got = reference_tokens(ctx.target, ctx.device, req["prompt_ids"], req["output_tokens"])
    report["results"]["oracle"] = dict(tokens=got, match=got == want)
    print(f"oracle            {got}  {'MATCH' if got == want else 'MISMATCH'}")

    # other requests that arrive with the canary, so decode is batched around it
    others = [dict(request_id="x0", arrival_ms=0, prompt_ids=[17] * 200, output_tokens=8),
              dict(request_id="x1", arrival_ms=0, prompt_ids=[21] * 40, output_tokens=8),
              dict(request_id="x2", arrival_ms=0, prompt_ids=req["prompt_ids"] * 3, output_tokens=8)]
    alone = [dict(req)]
    mixed = [others[0], dict(req), others[1], others[2]]

    for variant in [v for v in args.variants.split(",") if v]:
        make = factory_for(variant, ctx)
        warmup(make)
        for label, reqs in (("alone", alone), ("mixed", mixed)):
            toks = replay(make(), reqs)["token_ids"][req["request_id"]]
            ok = toks == want
            report["results"][f"{variant}/{label}"] = dict(tokens=toks, match=ok)
            print(f"{variant + '/' + label:<18}{toks}  {'MATCH' if ok else 'MISMATCH'}")

    report["all_match"] = all(r["match"] for r in report["results"].values())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print("CANARY ALL MATCH" if report["all_match"] else "CANARY MISMATCH: see " + args.out)


if __name__ == "__main__":
    main()
