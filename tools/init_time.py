"""How long the judge waits before the first request (T4):   python tools/init_time.py

Times loading the model and the first `make_engine` call, which runs the self-check and the warm-up
once per process (limit: 120 s).  Later calls reuse the result.  Writes results/init_time.json.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_practice import load_context  # noqa: E402
import submission  # noqa: E402

t0 = time.perf_counter()
ctx = load_context()
t1 = time.perf_counter()
engine = submission.make_engine(ctx, "optimized")
t2 = time.perf_counter()
submission.make_engine(ctx, "optimized")
t3 = time.perf_counter()
out = dict(model_load_s=t1 - t0, engine_init_s=t2 - t1, next_engine_init_s=t3 - t2, self_check=engine.exact_status,
           head_margin=engine.fast.head_margin, largest_head_error=engine.counters["head_error"])
(ROOT / "results" / "init_time.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"model load {t1 - t0:.1f} s, first make_engine {t2 - t1:.1f} s (limit 120 s), next one {t3 - t2:.2f} s, "
      f"self-check: {engine.exact_status}")
