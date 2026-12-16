#!/usr/bin/env bash
# Tables 1, 2, 3 and 5: prediction quality of every released world model.
# Results go to work_dirs/eval/{auto_play,task_rollouts}/<model>/results.json.
# Each run takes ~15-20 min on one GPU.
set -euo pipefail

evaluate() {  # <eval config> <model> <output subdir>
  python -m world_model.evaluate --config "configs/eval/$1.yaml" \
    --wm-checkpoint "checkpoints/world_model/$2.pt" --output-dir "work_dirs/eval/$3/$2"
}

for env in mug bottle sweep; do
  for m in h2 h4 h2_a2 h2_a4; do
    evaluate "${env}_auto_play" "${env}_${m}" auto_play            # Table 1
    evaluate "${env}_task_rollouts" "${env}_${m}" task_rollouts    # Table 2
  done
done

for m in h2_a2_iaph4 h2_a4_iaph4; do                               # Table 5
  evaluate mug_task_rollouts "mug_${m}" task_rollouts
done

for m in h1 h2 h1_a1 h1_a2; do                                     # Table 3
  evaluate stir_auto_play "stir_${m}" auto_play
  evaluate stir_task_rollouts "stir_${m}" task_rollouts
done

python -m analysis.print_tables
