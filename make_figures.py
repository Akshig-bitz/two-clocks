"""Figures for the report from a run file written by run_practice.py.

    python make_figures.py --run results/practice.json --out figures

1_summary.png        Burst p95 time to first token and Pressure p95 worst gap per variant
                     (median of the trials; two panels, each with its own scale)
2_pressure_gaps.png  every gap between consecutive tokens of the steady streams, over time,
                     one panel per variant: where the stalls happen
3_step_log.png       the optimized engine's step log on Pressure: decode time and prefill time
                     of every step (the gap a running stream sees is about one step long)
Each figure also gets a .csv with the plotted numbers (the table view).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from replay import p95  # noqa: E402

# validated categorical slots 1-3 (all-pairs safe), text inks, surface
COLORS = {"baseline": "#257de0", "optimized": "#f47230", "ablation": "#00b894"}
SERIES = ["#257de0", "#f47230"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ORDER = ["baseline", "optimized", "ablation"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.titlesize": 11, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def steady_ids(path="public-workloads.json"):
    w = json.loads(Path(path).read_text(encoding="utf-8"))
    return [r["request_id"] for r in w["pressure"] if r.get("steady")]


def ttft_p95(t):
    return p95([t["commit_ms"][r][0] - t["scheduled_arrival_ms"][r] for r in t["commit_ms"]])


def worst_gap_p95(t, steady):
    return p95([max(b - a for a, b in zip(c, c[1:])) for c in (t["commit_ms"][s] for s in steady)])


def variants(run, wl):
    have = list(run["workloads"][wl])
    return [v for v in ORDER if v in have] + [v for v in have if v not in ORDER]


def color(v):
    return COLORS.get(v, "#6a4ce2" if "batched" in v else "#ee7fac")


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fig_summary(run, steady, out):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    rows = []
    for ax, (wl, title, fn) in zip(axes, [("burst", "Burst: p95 time to first token", ttft_p95),
                                          ("pressure", "Pressure: p95 worst gap (steady streams)",
                                           lambda t: worst_gap_p95(t, steady))]):
        vs = variants(run, wl)
        vals = [statistics.median(fn(t) for t in run["workloads"][wl][v]["trials"]) for v in vs]
        bars = ax.bar(range(len(vs)), vals, width=0.55, color=[color(v) for v in vs],
                      edgecolor=SURFACE, linewidth=2)
        for b, val in zip(bars, vals):
            ax.annotate(f"{val:,.0f} ms", (b.get_x() + b.get_width() / 2, val), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=9)
        ax.set_xticks(range(len(vs)), [v.replace(":", "\n") for v in vs])
        ax.set_title(title, loc="left")
        ax.set_ylabel("milliseconds (median of trials)")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(vals) * 1.18)
        rows += [(wl, v, round(x, 2)) for v, x in zip(vs, vals)]
    fig.tight_layout()
    fig.savefig(out / "1_summary.png")
    write_csv(out / "1_summary.csv", ["workload", "variant", "median_ms"], rows)


def fig_gaps(run, steady, out):
    vs = variants(run, "pressure")
    fig, axes = plt.subplots(len(vs), 1, figsize=(8, 1.9 * len(vs) + 0.4), sharex=True, sharey=True)
    axes = [axes] if len(vs) == 1 else axes
    rows = []
    for ax, v in zip(axes, vs):
        t = run["workloads"]["pressure"][v]["trials"][0]
        xs, ys = [], []
        for s in steady:
            c = t["commit_ms"][s]
            for a, b in zip(c, c[1:]):
                xs.append(b)
                ys.append(b - a)
                rows.append((v, s, round(b, 2), round(b - a, 2)))
        ax.scatter(xs, ys, s=10, color=color(v), edgecolors=SURFACE, linewidths=0.6, zorder=3)
        worst = max(ys)
        i = ys.index(worst)
        ax.annotate(f"worst {worst:.0f} ms", (xs[i], worst), xytext=(0, 6), textcoords="offset points",
                    color=INK, fontsize=9, ha="center", va="bottom")
        ax.set_title(f"{v}  (trial 1)", loc="left")
        ax.margins(y=0.16)                                   # room for the label above the worst gap
        ax.set_ylabel("gap (ms)")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("time of the later token (ms from replay start)")
    fig.suptitle("Pressure: every gap between consecutive tokens of the four steady streams",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "2_pressure_gaps.png")
    write_csv(out / "2_pressure_gaps.csv", ["variant", "stream", "token_time_ms", "gap_ms"], rows)


def fig_steps(run, out, variant="optimized"):
    t = run["workloads"]["pressure"].get(variant, {}).get("trials", [{}])[0]
    log = t.get("engine_trace")
    if not log:
        return False
    start = [r[0] for r in log]
    dec = [r[2] for r in log]
    pre = [r[4] for r in log]
    width = [max(1.0, (start[i + 1] - start[i]) * 0.8) if i + 1 < len(start) else 20 for i in range(len(start))]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(start, dec, width=width, align="edge", color=SERIES[0], edgecolor=SURFACE, linewidth=1, label="decode")
    ax.bar(start, pre, width=width, align="edge", bottom=dec, color=SERIES[1], edgecolor=SURFACE,
           linewidth=1, label="prefill layers")
    ax.set_title(f"Pressure, {variant}: time spent in each engine step", loc="left")
    ax.set_xlabel("step start (ms from replay start)")
    ax.set_ylabel("milliseconds")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "3_step_log.png")
    write_csv(out / "3_step_log.csv", ["t_ms", "streams_decoding", "decode_ms", "prefill_layers",
                                       "prefill_ms", "step_ms"], log)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/practice.json")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    run = json.loads(Path(args.run).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    steady = steady_ids()
    fig_summary(run, steady, out)
    fig_gaps(run, steady, out)
    made = fig_steps(run, out)
    print("wrote", sorted(p.name for p in out.iterdir()), "" if made else "(no step log for optimized)")


if __name__ == "__main__":
    main()
