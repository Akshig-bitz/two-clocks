"""Judge adapter. `make_engine(context, variant)` returns a fresh engine object.

optimized : exact batched decode with a quick vocabulary projection, layer-split prefill with a
            time budget, prefix reuse
ablation  : the same engine with ONLY batched decode switched off (one request per forward)
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                     # find engine.py wherever the judge imports us from
    sys.path.insert(0, _HERE)

from engine import OptimizedEngine            # noqa: E402


def make_engine(context, variant, **options):
    if variant == "optimized":
        return OptimizedEngine(context, **{"decode_mode": "exact", **options})
    if variant == "ablation":
        return OptimizedEngine(context, **{**options, "decode_mode": "single"})
    raise ValueError(f"unknown variant {variant!r}")
