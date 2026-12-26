"""Summarize the five extra workloads (results/variant_*.json) into results/variant_summary.json.

For every workload and variant: median over trials of Burst p95 time to first token and
Pressure p95 worst gap, the baseline/optimized ratio, and whether every trial's output tokens
are identical to the baseline's (the baseline runs each request alone, like the oracle).
CPU only:  python tools/summarize_variants.py
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replay import metrics  # noqa: E402

KEY = {"burst": "ttft_p95_ms", "pressure": "worst_gap_p95_ms"}
summary = {}
for path in sorted((ROOT / "results").glob("variant_*.json")):
    if path.name.endswith("_summary.json") or path.name == "variant_summary.json":
        continue
    name = path.stem.split("_")[1]
    trace = json.loads((ROOT / "traces" / f"variant-{name}.json").read_text())
    run = json.loads(path.read_text())
    summary[name] = {}
    for fam, runs in run["workloads"].items():
        reqs, pressure = trace[fam], fam == "pressure"
        ref = runs["baseline"]["trials"][0]["token_ids"]
        row = dict(requests=len(reqs))
        for variant, r in runs.items():
            ms = [metrics(t, reqs, ref, pressure) for t in r["trials"]]
            row[f"{variant}_ms"] = round(st.median(m[KEY[fam]] for m in ms), 1)
            row[f"{variant}_same_tokens_as_baseline"] = all(m["exact_fraction"] == 1.0 for m in ms)
        row["ratio"] = round(row["baseline_ms"] / row["optimized_ms"], 2)
        summary[name][fam] = row
        print(f"{name} {fam:<8} baseline {row['baseline_ms']:>8.0f} ms  optimized {row['optimized_ms']:>7.0f} ms"
              f"  {row['ratio']:.2f}x  same tokens: {row['optimized_same_tokens_as_baseline']}")
(ROOT / "results" / "variant_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("wrote results/variant_summary.json")
