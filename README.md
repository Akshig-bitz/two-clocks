# Drafts on Two Clocks: batched decode, layer-split prefill and a time-budget scheduler

Individual submission to the IICPC hackathon "Drafts on Two Clocks".
Target model: Qwen2.5-1.5B (FP16) on one Colab T4. The greedy output of the target model is the
correctness contract, so every mechanism below is built to leave the committed tokens unchanged.

## The idea in one paragraph

A step of the engine is "decode one token for every running stream, then do some prompt
(prefill) work". The time of that step is exactly the gap a running stream sees, and the
prefill work done in it decides how soon new requests get their first token. The engine
makes decoding cheap (one exactly-batched forward pass for all streams) and then makes prefill
*divisible*: a 128-token chunk can be advanced a few decoder layers at a time. Each step
gets a measured time budget, and the prefill work is packed into it.

## Results (Colab T4, 26 Dec 2026, median of 3 trials)

| Variant | Burst p95 TTFT (ms) | Pressure p95 worst gap (ms) | Exact requests |
| --- | --- | --- | --- |
| Baseline | 8119 | 429 | 100% |
| **Optimized** | **4431 (1.83x faster)** | **190 (2.26x smaller)** | 100% |
| Ablation (batched decode off) | 7395 | 462 | 100% |

Every trial of every variant was token-exact (`results/practice_summary.json`, raw run
`results/practice.json`, figures in `figures/`). On five extra workloads unlike the public
ones the optimized engine is 1.70-2.60x faster on Burst and 1.63-2.39x on Pressure, with the
same tokens as the baseline in every trial (`results/variant_summary.json`). It reproduces the
organisers' official Qwen canary alone and inside a batch (`results/canary.txt`), passes 96/96
random GPU exactness requests (`results/gpu_exactness.txt`), and its one-time warm-up and
self-check take 23 s (`results/init_time.json`, limit 120 s).

## Mechanisms

| Mechanism | Where | Why it preserves the exact output |
| --- | --- | --- |
| **Exact batched decode**: one pass advances every running request; the q, o, gate, up and down projections are computed as a batch of 1-row products (`torch.bmm` with the weight shared); the k and v projections and the vocabulary projection run one row at a time; RMSNorm means are taken over groups of at most 3 rows; the new KV entries of all rows are written with one `torch._foreach_copy_` call per layer | `engine.py`, `FastQwen._lin`, `_head`, `decode` | Measured on the T4 (`tests/row_invariance.py`): a plain batched matrix product rounds every row differently from the same row alone, so plain batching flipped 1 request in 60 in a random GPU test, at an exact tie. A batch of 1-row products reproduces the batch-1 numbers exactly (`tests/exact_batching.py`); the k/v projections, the vocabulary projection and RMSNorm over 4 or more rows were found not to be, so they are split as described; attention stays per request. At warm-up the engine checks batched against one-at-a-time bit for bit and falls back to one request per pass if anything differs. |
| **Layer-split prefill**: a 128-token chunk may run some of its 28 decoder layers in one step and the rest in later steps | `engine.py`, `FastQwen.start_prefill / run_layers / finish_prefill` | The same operations run on the same tensor shapes in the same order; only the time at which they run changes. Chunk boundaries stay at the oracle's 128 tokens. Bit-identical in `tests/test_engine_cpu.py`. |
| **Time-budget scheduler**: each step may spend `max(gap_factor x decode time, min_step_ms)` in total (defaults 1.25 and 130 ms, chosen by a 3-trial sweep, see `results/sweep_*.json`); prefill layers fill whatever is left. With nothing decoding, prefill runs for up to `idle_ms` per step. Costs are measured at warm-up and updated during the run. | `engine.py`, `OptimizedEngine.step / _prefill` | Decides only *when* work happens. Prefill is served in arrival order. |
| **Prefix reuse**: KV tensors at each 128-token boundary and the first token of each complete prompt are reused by later requests with the same leading blocks | `engine.py`, `_try_reuse / _remember` | A block's KV depends only on the tokens before it and the boundaries match the oracle's. Only inputs seen in the current replay are used. |
| **Preallocated attention memory**: one KV buffer per request for its whole life (prompt + output length is known at admission) | `engine.py`, `KV` | Same values in the same layout per head; removes the per-step re-allocation and copy of the growing history, which the step log showed as decode time creeping from 89 to 145 ms. |
| **Spike removal**: one-time warm-up of every decode batch size 1-8 and every chunk length 1-128 on synthetic tokens; Python's garbage collector paused inside `step` | `engine.py`, `warm_up`, `OptimizedEngine.step` | No numerical effect; removes one-time setup costs and collector pauses from timed steps. |

**Tried and not adopted: planning the prefill budget against the next decode pass**
(`plan_next=1`, optionally with `max_step_ms`). In the scheduler model it lowered both clocks, but
in a 3-trial T4 comparison (`results/sweep_plan_next.json`) it was no better than the default on
either clock, so it stays an option, switched off.

**Tried and not adopted: finishing a nearly-done last prefill chunk in the same step**
(`finish_ms`). On the T4 over 3 runs (`results/sweep_finish.json`), finish_ms=15 cut Burst p95 TTFT
from 4,086 to 3,767 ms but raised Pressure p95 worst gap from 177 to 189 ms (baseline 7,948 / 387 ms
in the same session). The Burst gain is smaller than session noise on Pressure, so it stays an
option, switched off.

**Tried and rejected: CUDA graphs.** Recording the fixed-shape parts of the forward pass failed the
engine's bit-for-bit self-check on the T4, so they were removed. Plain batched decode (`decode_mode=batched`)
is kept only as a comparison point because it is not exact.

`FastQwen` is a hand-written forward pass for Qwen2 that calls the model's own modules with the
same SDPA arguments that `transformers` 5.15.1 uses at batch size 1. In the CPU tests it matches
`Qwen2ForCausalLM` within a small tolerance (the measured difference was zero); exactness on the
T4 is checked against the oracle by `run_practice.py` and `tests/gpu_exactness.py`.

Every step is logged (`engine_trace` in `results/practice.json`):
`(time_ms, streams_decoding, decode_ms, prefill_layers, prefill_ms, step_ms)`.

## Variants (`submission.py`)

* `baseline` (`baseline.py`): the target-only reference from the problem statement.
* `optimized`: all mechanisms above (`decode_mode=exact`).
* `ablation`: identical to `optimized` except that batched decode is switched off
  (one request per forward pass).

Options can be changed from the command line, e.g. `optimized:gap_factor=3`, `optimized:min_step_ms=0`,
`optimized:prefix_cache=0` or `optimized:gap_factor=1000` (effectively no layer splitting) or `optimized:decode_mode=batched` (plain, inexact batching, for comparison).

## Reproduce the practice experiment (Colab T4)

Select **Runtime -> Change runtime type -> T4 GPU**, then:

```bash
git clone https://github.com/Akshig-bitz/two-clocks.git && cd two-clocks
python benchmark/setup_t4.py     # pinned PyTorch / Transformers, checks the T4
python run_practice.py           # writes results/practice.json and results/practice_summary.json
```

`run_practice.py` tokenizes the public workloads if `public-inputs.json` is missing, computes the
oracle outputs, then replays baseline, optimized and ablation three times each on the Burst and
Streaming Pressure traces and prints exact-request fraction, makespan, p95 time to first token,
p95 worst gap and peak allocated GPU MiB per trial.

## Figures for the report

```bash
python make_figures.py --run results/practice.json --out figures
```

Writes `1_summary.png` (Burst p95 TTFT and Pressure p95 worst gap per variant), `2_pressure_gaps.png`
(every gap of the steady streams over time), `3_step_log.png` (decode vs prefill time of every
optimized step) and a `.csv` with the plotted numbers next to each.

## Run any trace and show its timestamp records (live check)

```bash
python run_trace.py --trace traces/mini-rehearsal.json            # optimized engine
python run_trace.py --trace <trace file> --baseline               # plus the baseline
```

The trace may be tokenized (like `public-inputs.json`) or text (like `public-workloads.json`).
For every request it prints release time, first-commit time, time to first token, largest gap
and whether the output matches the oracle, then the engine's counters and its step log, and
writes `results/live.json`. `traces/mini-rehearsal.json` is our own rehearsal trace shaped like the
live check (4 short burst requests; 4 steady streams and 2 long prompts).

## Tests

```bash
python tests/test_tiny_cpu.py         # CPU: baseline, replay driver, metrics, adapter canary
python tests/test_engine_cpu.py       # CPU: FastQwen vs HF, layer split, engines vs oracle, prefix reuse
python tests/fuzz_cpu.py 30 0         # CPU: random traces inside the official envelope
python tests/gpu_exactness.py         # T4: real model, random traces, every output vs the oracle
python tools/check_canary.py          # T4: official Qwen canary (4 tokens), alone and inside a batch
python probe.py                       # T4: per-forward timings and numerics measurements
python tests/row_invariance.py        # T4: which operations round differently when batched
python tests/exact_batching.py        # T4: batch of 1-row products vs one row alone
python tools/schedule_sim.py          # CPU: scheduler model, compares settings in seconds
python tools/diagnostics/eb_all.py    # T4: per-operation exactness of batched decode, B=2..8
python tools/diagnostics/norm_diff.py # T4: which non-matrix steps differ when batched
python run_trace.py --trace traces/variant-a.json --baseline   # T4: a workload unlike the public one
python run_practice.py --trace traces/variant-d.json --variants baseline,optimized --trials 3 --out results/variant_d.json
python tools/check_submission.py      # CPU: repository, results and report against the brief's requirements
python tools/summarize_variants.py    # CPU: medians and ratios of the five extra workloads -> results/variant_summary.json
```

## Files

| Path | Purpose |
| --- | --- |
| `submission.py` | Judge adapter, exports `make_engine(context, variant)` |
| `engine.py` | Optimized engine (`FastQwen`, `KV`, `OptimizedEngine`, `warm_up`, `verify_exact_batching`) |
| `baseline.py` | Reference engine used for comparison |
| `oracle.py` | Independent answer key: each request alone, 128-token chunks, greedy |
| `replay.py` | Practice driver, timestamps and metrics |
| `run_practice.py` | The experiment command |
| `run_trace.py` | Run any trace and print per-request timestamp records |
| `make_figures.py` | Report figures from a run file |
| `traces/` | Rehearsal trace for the live check |
| `probe.py` | Timing and numerics measurements |
| `tools/make_variant_traces.py`, `traces/variant-*.json` | Five extra Burst / Pressure workloads unlike the public ones (a: more, shorter requests; b: long prompts; c: everything at once; d: light load; e: trickle), to check that gains and exactness carry over; `tools/summarize_variants.py` writes `results/variant_summary.json` |
| `tools/diagnostics/` | T4 scripts that located each source of batched-vs-single differences (per-op table for B=2..8, RMSNorm) |
| `qwen-canary.json`, `tools/check_canary.py` | Official Qwen canary from the organisers (4 reference tokens from a Colab T4) and the check that every variant reproduces them, alone and batched |
| `tools/schedule_sim.py` | Offline model of the scheduler (measured T4 costs) used to shortlist settings before GPU runs |
| `tests/` | CPU and GPU tests |
| `results/` | Raw outputs |
| `docs/` | Problem statement and scoring rules from the participant kit |
| `report.pdf` | Project report |

## Credits

The kit (problem statement, `benchmark/`, `public-workloads.json`, `adapter-canary.json`, `qwen-canary.json`, notebook) was
provided by IICPC. Contributions, reused code and the tools used are listed in the report.
