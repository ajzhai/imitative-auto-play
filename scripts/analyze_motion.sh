#!/usr/bin/env bash
# Figures 4 and 5: object / robot motion in the sim play data.
# Fig. 4 also needs the Table 2 results (scripts/eval_prediction.sh).
# Auto-play datasets need their <name>.sim_qpos.h5 sidecar next to the h5 (released with the data,
# or rebuilt with: python -m sim.reconstruct_sim_qpos data/converted_h5/<name>).
set -euo pipefail
export MUJOCO_GL=egl
mkdir -p work_dirs/motion

for env in mug bottle sweep; do
  for m in h2 h2_a2 h2_a4 h4; do   # total motion in each world-model training set (train split)
    python -m analysis.analyze_object_motion "configs/data/${env}_${m}.yaml" \
      --out "work_dirs/motion/${env}_${m}.json"
  done
  # per-minute motion over the 5-minute auto-play episodes
  python -m analysis.analyze_object_motion "configs/data/${env}_auto.yaml" --bin-seconds 60 \
    --out "work_dirs/motion/${env}_auto_bins.json"
done

python -m analysis.plot_motion_vs_psnr     # -> work_dirs/figures/fig4_motion_vs_psnr.{png,pdf}
python -m analysis.plot_motion_over_time   # -> work_dirs/figures/fig5_motion_over_time.{png,pdf}
