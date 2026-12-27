# Drafts on Two Clocks: exact batched decode, layer-split prefill and a time-budget scheduler

Individual submission to the IICPC hackathon "Drafts on Two Clocks".
Target model: Qwen2.5-1.5B (FP16) on one Colab T4. The greedy output of the target model is the
correctness contract, so every mechanism below is built to leave the committed tokens unchanged.

## The idea in one paragraph

A step of the engine is "decode one token for every running stream, then do some prompt
(prefill) work". A running stream waits about one step for its next token, and the
prefill work done in a step decides how soon new requests get their first token. The engine
makes decoding cheap (one exactly-batched forward pass for all streams) and then makes prefill
*divisible*: a 128-token chunk can be advanced a few decoder layers at a time. Each step
gets a measured time budget, and the prefill work is packed into it.

## Results (Colab T4, 28 Dec 2026, median of 3 trials)

| Variant | Burst p95 TTFT (ms) | Pressure p95 worst gap (ms) | Exact requests |
| --- | --- | --- | --- |
| Baseline | 7821 | 401 | 100% |
| **Optimized** | **3200 (2.44x faster)** | **146 (2.74x smaller)** | 100% |
| Ablation (batched decode off) | 6643 | 345 | 100% |

![Burst p95 time to first token and Pressure p95 worst gap for each variant](figures/1_summary.png)

* Every trial of every variant was token-exact (`results/practice_summary.json`).
* On five extra workloads made after the settings were final, the optimized engine is 1.97-8.36x faster
  on Burst and 2.09-2.85x on Pressure, with the baseline's tokens in every trial
  (`results/variant_summary.json`).
* All 15.8 million scores and 78.7 million stored K/V values compared with transformers' own forward
  pass are bit-identical (`results/bit_identical.txt`), and 192/192 random GPU requests match the
  oracle (`results/gpu_exactness.txt`).
* The organizers' official Qwen canary is reproduced alone and inside a batch (`results/canary.txt`).
* The one-time warm-up and self-check take 20 s (`results/init_time.json`, limit 120 s).

## Mechanisms

| Mechanism | Where | Why it preserves the exact output |
| --- | --- | --- |
| **Exact batched decode**: one pass advances every running request. The q, o, gate, up and down projections are computed as a batch of 1-row products (`torch.bmm` with the weight shared); k and v run one row at a time; RMSNorm means are taken over groups of at most 3 rows; all new KV entries of a layer are written with one `torch._foreach_copy_` call | `engine.py`: `FastQwen.decode`, `_lin`, `_rows`, `_norm` | Measured on the T4: a plain batched matrix product rounds every row differently from the same row alone (`tests/row_invariance.py`), so plain batching changed 2 of 60 requests in a random GPU test (`results/gpu_exactness_plain.txt`). A batch of 1-row products reproduces the batch-1 numbers exactly (`tests/exact_batching.py`); k, v and RMSNorm over 4 or more rows were found not to (`results/diag_eb_all.txt`, `diag_norm_diff.txt`), so they are split as described. Attention stays per request. At warm-up the engine checks batched against one-at-a-time bit for bit and falls back to one request per pass if anything differs. |
| **Quick vocabulary projection**: the last and largest product of a pass is not exact when batched, but only its best token is needed. One ordinary batched product scores all rows; a row whose best token leads by 0.25 or less is computed again alone | `engine.py`: `FastQwen._head_quick` | Batched and one-row scores differ by at most 0.016 on the T4 (`results/decode_costs.txt`, checked again at every warm-up), so a lead of more than 0.25 cannot be changed by rounding. 17 of 272 tokens needed the second look on Burst (`head_rechecks`). |
| **Fewer GPU launches per layer**: q and k are rotated together, and views of the KV buffers are made once per request | `engine.py`: `FastQwen._pre`, `KV` | The same element-by-element arithmetic. Bit-identical to transformers (`tests/bit_identical.py`). |
| **Layer-split prefill**: a 128-token chunk may run some of its 28 decoder layers in one step and the rest in later steps | `engine.py`: `FastQwen.start_prefill`, `run_layers`, `finish_prefill` | The same operations run on the same tensor shapes in the same order; only the time at which they run changes. Chunk boundaries stay at the oracle's 128 tokens. |
| **Time-budget scheduler**: each step may spend `max(gap_factor x decode time, min_step_ms)` in total (defaults 1.25 and 110 ms); prefill layers fill whatever is left. With nothing decoding, prefill runs for up to `idle_ms` per step. Costs are measured at warm-up and updated during the run | `engine.py`: `OptimizedEngine.step`, `_prefill` | Decides only *when* work happens. Prefill is served in arrival order. |
| **Prefix reuse**: KV tensors at each 128-token boundary and the first token of each complete prompt are reused by later requests with the same leading blocks | `engine.py`: `_try_reuse`, `_remember` | A block's KV depends only on the tokens before it and the boundaries match the oracle's. Only inputs seen in the current replay are used. |
| **Preallocated attention memory**: one KV buffer per request for its whole life (prompt + output length is known at admission) | `engine.py`: `KV` | Same values in the same layout per head; removes the per-step copy of the growing history. |
| **Spike removal**: one-time warm-up of every decode batch size 1-8 and every chunk length 1-128 on synthetic tokens; Python's garbage collector is paused inside `step` | `engine.py`: `warm_up`, `OptimizedEngine.step` | No numerical effect. |

Every step is logged (`engine_trace` in `results/practice.json`):
`(time_ms, streams_decoding, decode_ms, prefill_layers, prefill_ms, step_ms)`.

## From the first version to this one

The first version of the engine (commit `cceec61`) reached 1.83x on Burst. Timing every operation of an
exact pass (`tools/diagnostics/decode_costs.py`) showed why: exact batching saves launches but not GPU
work, and the vocabulary projection alone took 19 of 133 ms for eight requests. The quick vocabulary
projection, fewer launches per layer and a minimum step of 110 instead of 130 ms came from that. In one
session (`results/engine_comparison.json`, where `committed` is the first version):

| | Baseline | First version | This version |
| --- | --- | --- | --- |
| Burst p95 TTFT (ms) | 8158 | 4218 | 3274 |
| Pressure p95 worst gap (ms) | 408 | 183 | 140 |

## Tried and not adopted

| Idea | Option | What happened |
| --- | --- | --- |
| Cut the large weight matrices into slices that fit the GPU's 4 MB cache, so requests share one read | `slice_kb` | Exact, and the MLP products got 30-40% faster, but the extra launches made a pass slower for 4-6 requests and only 5-7% faster for 7-8 (`results/decode_costs.txt`) |
| Plan the prefill budget against the next decode pass | `plan_next`, `max_step_ms` | No better on either clock (`results/sweep_plan_next.json`, first version) |
| Run slightly over budget to finish a prompt | `finish_ms` | Burst 4086 to 3767 ms, but Pressure 177 to 189 ms (`results/sweep_finish.json`, first version) |
| Record the fixed-shape parts of the pass as CUDA graphs | removed | Failed the bit-for-bit self-check on the T4 |
| Plain batched decode | `decode_mode=batched` | Fast but not exact; kept only for comparison |

## Variants (`submission.py`)

* `baseline` (`baseline.py`): the target-only reference from the problem statement.
* `optimized`: all mechanisms above (`decode_mode=exact`).
* `ablation`: identical to `optimized` except that batched decode is switched off
  (one request per forward pass).

Options can be changed from the command line and joined with `+`, e.g. `optimized:min_step_ms=130`,
`optimized:prefix_cache=0`, `optimized:gap_factor=1.5+fast_head=0` or `optimized:gap_factor=1000`
(effectively no layer splitting).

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
p95 worst gap and peak allocated GPU MiB per trial. It takes about 5 minutes.

Or open the notebook, which does the same: [reproduce.ipynb in Colab](https://colab.research.google.com/github/Akshig-bitz/two-clocks/blob/main/reproduce.ipynb).

## Where each number in the report comes from

| In the report | Raw data |
| --- | --- |
| Table 1, all figures, step table, counters (sections 2 to 4) | `results/practice.json` |
| Table 2, extra workloads | `results/variant_a.json` to `variant_e.json`, `results/variant_summary.json` |
| Profile of one request (section 1) | `results/probe.txt` |
| Exactness (sections 2.3 and 3) | `results/gpu_exactness.txt`, `gpu_exactness_plain.txt`, `bit_identical.txt`, `canary.txt` |
| Cost of each operation, weight slices (sections 4.2, 4.5, 4.6) | `results/decode_costs.txt` |
| First version against this one (section 4.2) | `results/engine_comparison.json`, `results/first_version_26dec.json` |
| Budget factor and minimum step of the first version (section 4.4) | `results/sweep_gap_factor.json`, `sweep_min_step.json` |
| Rejected ideas (section 4.5) | `results/sweep_plan_next.json`, `sweep_finish.json` |
| Spread between sessions (section 4.6) | `results/first_version_15dec.json`, `first_version_26dec.json`, `sweep_plan_next.json`, `sweep_finish.json`, `engine_comparison.json` |

## Figures

```bash
python make_figures.py --run results/practice.json --out figures     # needs matplotlib
```

Writes `1_summary.png` (Burst p95 TTFT and Pressure p95 worst gap per variant), `2_pressure_gaps.png`
(every gap of the steady streams over time), `3_step_log.png` (decode vs prefill time of every
optimized step) and a `.csv` with the plotted numbers next to each.

## Run any trace and show its timestamp records (live check)

```bash
python run_trace.py --trace traces/mini-rehearsal.json            # optimized engine
python run_trace.py --trace <trace file> --baseline               # plus the baseline
```

The trace may be tokenized (like `public-inputs.json`) or text (like `public-workloads.json`), and
may hold both workloads, one of them, or a plain list of requests.
For every request it prints release time, first-commit time, time to first token, largest gap
and whether the output matches the oracle, then the engine's counters and its step log, and
writes `results/live.json`. `traces/mini-rehearsal.json` is a rehearsal trace shaped like the
live check (4 short burst requests; 4 steady streams and 2 long prompts).

## Tests

```bash
# CPU, tiny random model, no download
python tests/test_tiny_cpu.py         # baseline, replay driver, metrics, adapter canary
python tests/test_engine_cpu.py       # forward pass vs transformers, layer split, engines vs oracle, prefix reuse
python tests/test_fast_paths_cpu.py   # quick vocabulary projection under added rounding noise, weight slices, fallbacks
python tests/fuzz_cpu.py 30 0         # random traces inside the official envelope, eleven engine variants
python tests/bit_identical.py --tiny  # every score and K/V value against transformers
python tools/check_submission.py      # repository, results and report against the brief's requirements

# T4, real model
python tests/bit_identical.py         # every score and K/V value against transformers, bit for bit
python tests/gpu_exactness.py --traces 8   # random traces, every output against the oracle
python tools/check_canary.py          # official Qwen canary, alone and inside a batch
python tests/row_invariance.py        # which operations round differently when batched
python tests/exact_batching.py        # batch of 1-row products vs one row alone
python tools/diagnostics/decode_costs.py   # cost of every operation, weight slices, launch time vs total time
python tools/diagnostics/eb_all.py    # per-operation exactness of batched decode, 2 to 8 rows
python tools/diagnostics/norm_diff.py # which non-matrix steps differ when batched
python tools/init_time.py             # start-up time
python probe.py                       # profile of transformers' forward pass
python run_practice.py --trace traces/variant-d.json --variants baseline,optimized --out results/variant_d.json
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
| `reproduce.ipynb` | Colab notebook that runs the practice experiment and the live-check rehearsal |
| `make_figures.py`, `figures/` | Figures from a run file |
| `probe.py` | Timing and numerics measurements made before the engine was written |
| `traces/variant-*.json`, `tools/make_variant_traces.py` | Five extra Burst / Pressure workloads unlike the public ones (a: more, shorter requests; b: long prompts; c: everything at once; d: light load; e: trickle), made after the settings were final |
| `tools/summarize_variants.py` | Medians and ratios of those workloads -> `results/variant_summary.json` |
| `tools/schedule_sim.py` | Offline model of the scheduler (measured T4 costs), used to shortlist settings before GPU runs |
| `tools/diagnostics/` | T4 scripts that located each source of batched-vs-single differences and the cost of each operation |
| `qwen-canary.json`, `tools/check_canary.py` | Official Qwen canary from the organizers and the check that every variant reproduces it |
| `tests/`, `results/` | CPU and GPU tests; raw outputs |
| `problem-statement.*`, `evaluation.*`, `colab.ipynb`, `benchmark/` | Brief, scoring rules, notebook and setup scripts from the participant kit, unchanged |
| `report.pdf` | Project report |

## Credits

The kit (problem statement, `benchmark/`, `public-workloads.json`, `adapter-canary.json`, `qwen-canary.json`, notebook) was
provided by IICPC. Contributions, reused code and the tools used are listed in the report.
