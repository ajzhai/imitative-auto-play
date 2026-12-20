"""Print the paper's tables from the evaluation outputs under work_dirs/.

    python -m analysis.print_tables [--work-dirs work_dirs]

Reads ``work_dirs/eval/{auto_play,task_rollouts}/<model>/results.json`` (world_model.evaluate) and
``work_dirs/planning/<run>/spread.json`` (planning.run_planning --repeats 5). Missing runs print "-".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SIM = ("mug", "bottle", "sweep")
SIM_ROWS = (("Human 4h", "h4"), ("Human 2h", "h2"), ("Human 2h + Auto 2h", "h2_a2"),
            ("Human 2h + Auto 4h", "h2_a4"))
STIR_ROWS = (("Human 2h", "h2"), ("Human 1h", "h1"), ("Human 1h + Auto 1h", "h1_a1"),
             ("Human 1h + Auto 2h", "h1_a2"))


def _quality(path: Path) -> str:
    """PSNR / SSIM / LPIPS / FID / FVD against ground truth, formatted like the paper."""
    if not path.exists():
        return "      -       -       -       -        -"
    r = json.load(open(path))
    o, d = r["overall"]["vs_gt"], r["distribution"]
    return (f"{o['psnr']:7.2f} {o['ssim']:7.3f} {o['lpips']:7.3f} "
            f"{d['fid']['vs_gt']:7.2f} {d['fvd']['vs_gt']['overall']:8.2f}")


def _quality_table(title: str, groups, root: Path) -> None:
    print(f"\n{title}")
    print(f"  {'':10s} {'Training Data':28s}    PSNR    SSIM   LPIPS     FID      FVD")
    for group, kind, model_prefix, rows in groups:
        for i, (label, key) in enumerate(rows):
            g = group if i == 0 else ""
            print(f"  {g:10s} {label:28s} " + _quality(root / "eval" / kind / f"{model_prefix}_{key}" / "results.json"))


def _planning(path: Path) -> str:
    if not path.exists():
        return "        -            -            -"
    red = json.load(open(path))["reduction"]
    cells = []
    for m in ("proprio", "obj_pos", "obj_ang"):  # mean ± std (ddof=0) of the per-run medians
        meds = np.asarray(red[m]["median_by_run"], float)
        cells.append(f"{meds.mean():5.1f} ± {meds.std():3.1f}")
    return "   ".join(cells)


def main() -> None:
    ap = argparse.ArgumentParser(description="Print the paper's tables from work_dirs/.")
    ap.add_argument("--work-dirs", type=Path, default=Path("work_dirs"))
    root = ap.parse_args().work_dirs

    _quality_table("Table 1. Prediction quality on unseen auto-play data.",
                   [(env.capitalize(), "auto_play", env, SIM_ROWS) for env in SIM], root)
    _quality_table("Table 2. Prediction quality on unseen task-policy rollout data.",
                   [(env.capitalize(), "task_rollouts", env, SIM_ROWS) for env in SIM], root)
    _quality_table("Table 3. Prediction quality on unseen real-world auto-play and task-policy rollouts.",
                   [("Auto-Play", "auto_play", "stir", STIR_ROWS),
                    ("Task-Pol.", "task_rollouts", "stir", STIR_ROWS)], root)

    print("\nTable 4. Planning: median % reduction in distance to the goal (mean ± std over 5 seeds).")
    print(f"  {'':8s} {'WM Training Data':22s}    Proprio.       Obj. Pos.      Obj. Rot.")
    for env in SIM:
        rows = [("No Planning", f"{env}_no_planning")] + [(lab, f"{env}_{key}") for lab, key in SIM_ROWS]
        for i, (label, run) in enumerate(rows):
            g = env.capitalize() if i == 0 else ""
            print(f"  {g:8s} {label:22s} " + _planning(root / "planning" / run / "spread.json"))

    print("\nTable 5. Prediction quality on unseen task-policy rollouts (Mug) vs. IAP training data.")
    print(f"  {'IAP Data':10s} {'WM Training Data':28s}    PSNR    SSIM   LPIPS     FID      FVD")
    tr = root / "eval" / "task_rollouts"
    for iap, label, model in (("N/A", "Human 2h", "mug_h2"), ("Human 2h", "Human 2h + Auto 2h", "mug_h2_a2"),
                              ("Human 2h", "Human 2h + Auto 4h", "mug_h2_a4"),
                              ("Human 4h", "Human 2h + Auto 2h", "mug_h2_a2_iaph4"),
                              ("Human 4h", "Human 2h + Auto 4h", "mug_h2_a4_iaph4")):
        print(f"  {iap:10s} {label:28s} " + _quality(tr / model / "results.json"))


if __name__ == "__main__":
    main()
