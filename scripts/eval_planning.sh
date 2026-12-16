#!/usr/bin/env bash
# Table 4: best-of-N planning with each world model, plus the "No Planning" baseline.
# Results go to work_dirs/planning/<run>/spread.json (5 repeats with torch seeds 0-4).
set -euo pipefail
export MUJOCO_GL=egl

for env in mug bottle sweep; do
  python -m planning.run_planning --config "configs/planning/${env}_no_planning.yaml" --repeats 5
  for m in h4 h2 h2_a2 h2_a4; do
    python -m planning.run_planning --config "configs/planning/${env}.yaml" --repeats 5 \
      --wm-checkpoint "checkpoints/world_model/${env}_${m}.pt" --output-dir "work_dirs/planning/${env}_${m}"
  done
done

python -m analysis.print_tables
