#!/usr/bin/env python3
"""Sim-free multi-GPU sharding: relaunch an entrypoint once per GPU as a subprocess.

Used by the closed-loop eval (``sim.eval_common``). Kept dependency-light (only stdlib — no torch/mujoco) so either side can
import it. Each shard is a fresh process so ``MUJOCO_EGL_DEVICE_ID`` + the CUDA device bind correctly
at import time (no fork/import-order hazards).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def parse_gpus(gpus_str) -> list:
    return [int(x) for x in gpus_str.split(",") if x.strip() != ""] if gpus_str else []


def add_parallel_args(parser: argparse.ArgumentParser) -> None:
    """Shared multi-GPU / sharding CLI flags for an entrypoint's parser."""
    parser.add_argument("--gpus", type=str, default=None,
                        help="comma-separated GPU ids to shard work across, e.g. 0,1,2,3")
    parser.add_argument("--device", type=str, default=None,
                        help="torch device override (default cfg.device); a shard sets its own cuda:<g>")
    parser.add_argument("--shard", type=int, default=None, help=argparse.SUPPRESS)      # internal
    parser.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)    # internal


def launch_shards(args, output_dir, *, aggregate=None, cleanup_globs=()) -> bool:
    """When ``--gpus`` lists >1 GPU (and this isn't already a shard), relaunch the exact command
    (``sys.orig_argv``) once per GPU with ``--shard i --num-shards N --device cuda:g`` and
    ``MUJOCO_EGL_DEVICE_ID=g``, wait for all, then call ``aggregate()`` if given. Returns True if it
    launched (the caller should then return).

    Call this AFTER all output_dir-affecting overrides are applied, so the shards (which re-parse the
    same argv) resolve the identical ``output_dir``. ``cleanup_globs`` are removed under
    ``output_dir`` first so aggregation/globbing only sees this run's shard outputs.
    """
    gpus = parse_gpus(args.gpus)
    if len(gpus) <= 1 or args.shard is not None:
        return False
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for pat in cleanup_globs:
        for f in out_root.glob(pat):
            f.unlink()
    # Relaunch the SAME entrypoint per GPU via ``uv run`` — this reconstructs the project env exactly
    # as the parent was launched (correct interpreter, ``import bc`` resolvable), which a bare
    # ``sys.executable`` subprocess does not reliably reproduce under uv's launch shim.
    # ``sys.orig_argv[1:]`` = ``-m <module> <args...>`` (the interpreter is dropped and re-provided).
    repo_root = str(Path(__file__).resolve().parent.parent)
    base = ["uv", "run", "--directory", repo_root, "python"] + list(sys.orig_argv[1:])
    procs = []
    for i, g in enumerate(gpus):
        env = {**os.environ, "MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": str(g)}
        cmd = base + ["--shard", str(i), "--num-shards", str(len(gpus)), "--device", f"cuda:{g}"]
        print(f"[parallel] launching shard {i + 1}/{len(gpus)} on GPU {g}", flush=True)
        procs.append((g, subprocess.Popen(cmd, env=env, cwd=repo_root)))
    codes = [(g, p.wait()) for g, p in procs]
    bad = [g for g, c in codes if c != 0]
    if bad:
        raise RuntimeError(f"[parallel] shard(s) on GPU {bad} exited non-zero")
    if aggregate is not None:
        aggregate()
    return True
