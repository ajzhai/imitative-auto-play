"""Shared goal-distance metric aggregation for evals + sweeps (stdlib only, no torch/mujoco).

Kept dependency-free so the sweep runner can import it without loading torch/mujoco.
"""

from __future__ import annotations

import math
from statistics import mean, median

# Per-step goal-distance metrics that carry ``{base}_start`` / ``{base}_final`` in episode summaries.
METRIC_BASES = ["proprio", "rgb", "obj_pos", "obj_ang", "latent"]

# Minimum initial error for an episode to count toward the % reduction. A tiny start (e.g. the mug
# already essentially at the goal pose) makes (start - final) / start explode — often hugely
# negative — so such episodes are excluded from the aggregate. Units: metres / radians.
MIN_START = {"obj_pos": 1e-3, "obj_ang": 1e-2}


def metric_pct_reductions(rows) -> dict:
    """Per-metric ``(mean, median, n)`` percent reduction ``(start - final) / start * 100`` across
    the given episode-summary dicts.

    Episodes whose start is non-finite, ``<= 0``, or below ``MIN_START[metric]`` are excluded (the
    tiny-start blow-up described above). Metrics with no surviving episodes are omitted.
    """
    out = {}
    for base in METRIC_BASES:
        thr = MIN_START.get(base, 0.0)
        red = []
        for r in rows:
            s, fin = r.get(f"{base}_start"), r.get(f"{base}_final")
            if not isinstance(s, (int, float)) or not isinstance(fin, (int, float)):
                continue
            if not (math.isfinite(s) and math.isfinite(fin)) or s <= 0 or s < thr:
                continue
            red.append((s - fin) / s * 100.0)
        if red:
            out[base] = (mean(red), median(red), len(red))
    return out
