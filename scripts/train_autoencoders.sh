#!/usr/bin/env bash
# Fine-tune the four DC-AE autoencoders (one per camera group per setting), exactly as in the paper.
# Constant lr 1e-5, weight decay 0.01, batch 16, latent L2 penalty 1e-5, grad clip 1.0 (defaults).
# Each run uses one GPU; --in-memory loads all training images into RAM.
set -euo pipefail

train_ae() {  # <name> <steps> <validation/checkpoint freq>
  python -m autoencoder.train --model dc_ae --dataset mixed_hdf5_jpeg --pre-resized \
    --data-dir "configs/autoencoder/$1.yaml" --run-name "$1" --checkpoint-dir "work_dirs/autoencoder/$1" \
    --max-steps "$2" --validation-freq "$3" --checkpoint-freq "$4" \
    --batch-size 16 --lr 1e-5 --amp --num-workers 16 --in-memory
}

train_ae sim_top    100000 5000 20000   # all three sim environments combined
train_ae sim_wrist  100000 5000 20000
train_ae stir_top    50000 2500 10000
train_ae stir_wrist  50000 2500 10000
