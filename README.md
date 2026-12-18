# Imitative Autonomous Play for Robotic World Model Data Collection

Code for the paper *Imitative Autonomous Play for Robotic World Model Data Collection*
(Albert J. Zhai, Huang Huang, Yide Shentu, Philipp Wu).

[Paper](https://arxiv.org/abs/2612.29261) · [Data](https://huggingface.co/datasets/ajzhai/imitative-auto-play-data) · [Checkpoints](https://huggingface.co/ajzhai/imitative-auto-play-checkpoints)

![Overview: human-teleoperated play data trains a behavior cloning policy, which then collects imitative autonomous play data on its own; the human and autonomous play data together are used for world model learning.](assets/overview.png)

A small amount of human-teleoperated play trains an **imitative auto-play (IAP) policy**, a
diffusion policy with no goal conditioning. The IAP policy then collects more play data on its own.
We train action-conditioned world models on human play alone or on human play plus auto-play. We
then evaluate their prediction quality and their usefulness for planning in three simulated
environments (Mug, Bottle, Sweep) and one real one (Stir).

## Setup

You need Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). Run all commands from the
repository root.

```bash
git clone https://github.com/ajzhai/imitative-auto-play.git && cd imitative-auto-play
uv sync                     # Python 3.11, PyTorch 2.12 (CUDA 13.0), MuJoCo 3.5.0
source .venv/bin/activate
```

The code runs with `HF_HUB_OFFLINE=1`, so download two pretrained files once:

```bash
# DC-AE config (needed to load the autoencoders)
HF_HUB_OFFLINE=0 python -c "from diffusers import AutoencoderDC; AutoencoderDC.load_config('mit-han-lab/dc-ae-f32c32-in-1.0-diffusers')"
# ResNet-18 weights (only needed to train policies)
HF_HUB_OFFLINE=0 python -c "import timm; timm.create_model('resnet18.a1_in1k', pretrained=True)"
```

The first evaluation also downloads the LPIPS (VGG) and Inception (FID) weights automatically. The
I3D network for FVD is included with the checkpoints.

Download the data and checkpoints into `data/` and `checkpoints/`:

```bash
hf download ajzhai/imitative-auto-play-data --repo-type dataset --local-dir data
hf download ajzhai/imitative-auto-play-checkpoints --local-dir checkpoints
```

## Names

Configs and checkpoints are named after the training data used in the paper:

| Name | Paper label |
|---|---|
| `mug_h2`, `bottle_h2`, `sweep_h2` | Human 2h (1 h prehensile + 1 h non-prehensile play) |
| `<env>_h4` | Human 4h |
| `<env>_h2_a2`, `<env>_h2_a4` | Human 2h + Auto 2h, Human 2h + Auto 4h |
| `mug_h2_a2_iaph4`, `mug_h2_a4_iaph4` | Table 5: the auto-play comes from an IAP policy trained on Human 4h |
| `stir_h1`, `stir_h2`, `stir_h1_a1`, `stir_h1_a2` | Stir: Human 1h, Human 2h, Human 1h + Auto 1h, Human 1h + Auto 2h |
| `iap_<env>_h2`, `iap_mug_h4`, `iap_stir_h1` | IAP policy and the human play it was trained on |
| `task_<env>` | Task policy trained on demonstrations (goal-conditioned in sim, not for Stir) |

A world model's name is the same in `configs/data/`, `configs/world_model/` and
`checkpoints/world_model/`.

## Reproduce the paper's results

These use the released checkpoints:

| Result | Command |
|---|---|
| Tables 1, 2, 3, 5 (prediction quality) | `bash scripts/eval_prediction.sh` |
| Table 4 (planning) | `bash scripts/eval_planning.sh` |
| Figs. 4, 5 (motion analysis) | `bash scripts/analyze_motion.sh` |
| Figs. 3, 7 (qualitative predictions) | `world_model.visualize` / `world_model.visualize_paper`, below |
| Fig. 6 (planning examples) | the imagined rollouts that Table 4 runs save under `work_dirs/planning/<run>/run_*/ep_*/intermediate/` |

Each script runs one command per model and then prints the tables
(`python -m analysis.print_tables`). For example, one row of Table 2:

```bash
python -m world_model.evaluate --config configs/eval/mug_task_rollouts.yaml \
    --wm-checkpoint checkpoints/world_model/mug_h2.pt --output-dir work_dirs/eval/task_rollouts/mug_h2
```

Qualitative predictions: `visualize` writes `seq_XX.png` for 20 clips, and `visualize_paper`
renders the paper strips for the clips you pick (the Stir example in Fig. 3 is `--seq 1`):

```bash
python -m world_model.visualize --config configs/visualize/mug.yaml \
    --wm-checkpoint checkpoints/world_model/mug_h2.pt --output-dir work_dirs/visualize/mug_h2
python -m world_model.visualize_paper --config configs/visualize/mug.yaml --seq 3 \
    --wm-checkpoint checkpoints/world_model/mug_h2.pt --output_dir work_dirs/visualize/mug_h2/paper
```

## Run the full pipeline

Each stage reads a YAML config and writes to `work_dirs/`. Downstream configs point at the
released files in `data/` and `checkpoints/`; to chain your own outputs, edit the paths.

1. **Autoencoders.** Fine-tune one DC-AE for the top camera and one for the wrist cameras, per
   setting: `bash scripts/train_autoencoders.sh`
2. **Latents.** Encode each dataset with its autoencoder:
   `python -m data_prep.preprocess_latents --config configs/preprocess/single_mug_play_prehensile.yaml`
3. **Policies.** Train the IAP and task policies:
   `python -m policy.train --config configs/policy/iap_mug_h2.yaml`.
   Policies read images straight from the h5 files, so these must be on local disk. If they
   are on a network drive, copy them with `python -m data_prep.stage_h5` and set `WM_H5_ROOT`.
4. **Auto-play.** Roll out the IAP policy in simulation (192 episodes of 5 minutes), then encode
   the result (step 2):
   `MUJOCO_GL=egl python -m sim.collect_auto_play --config configs/auto_play/mug_iap_h2.yaml`
5. **Task-policy test sets.** Run the task policy from 500 held-out demonstration states, then
   encode the result:
   `MUJOCO_GL=egl python -m sim.make_eval_set --config configs/eval_sets/mug.yaml`
6. **World models.**
   `torchrun --nproc_per_node=4 -m world_model.train --config configs/world_model/mug_h2_a2.yaml`.
   `batch_size` is per GPU. The paper used 4 GPUs × 16 for sim and 8 GPUs × 8 for Stir, a
   total of 64 in both cases.
7. **Evaluate.** See [Reproduce the paper's results](#reproduce-the-papers-results).

To start from raw recordings instead of the released h5 files:

```bash
# sim: re-render camera frames from the recorded sim states (the recorder's frames lagged the states)
MUJOCO_GL=egl python -m data_prep.rerender_sim_cameras <raw>/single_mug_play_prehensile \
    data/rerendered/sim_play_tasks_202609_iclr1/single_mug_play_prehensile --workers 24
# sim: episodes -> h5 (224 px JPEG + robot state); needs `uv sync --extra data-prep`
python -m data_prep.mcap_to_hdf5 data/rerendered/sim_play_tasks_202609_iclr1 \
    data/converted_h5/sim_play_tasks_202609_iclr1 --quality 95 --image-size 224 --skip-existing
# real (Stir): .vla recordings -> h5
python -m data_prep.vla_to_hdf5 data/real/play-stir-prehensile data/converted_h5/play_stir_prehensile \
    --quality 95 --image-size 224 --target-hz 25
# demos: index an h5 for policy training without autoencoder latents
python -m data_prep.prepare_image_dataset --h5 data/converted_h5/sim_play_tasks_202609_demo/single_mug_play_demo.h5 \
    --output data/wm_latents/single_mug_play_demo_img
```

## Data

| Path | Contents |
|---|---|
| `data/rerendered/sim_play_tasks_202609_{iclr1,demo}/<task>/<episode>/` | Sim human play and demos: the scene (`scene_assembled.xml`) and sim-state log, used as reset states |
| `data/converted_h5/<dataset>/` | Images (224 px JPEG) and robot state for every frame |
| `data/wm_latents/<dataset>/` | DC-AE latents, state streams and the episode index |
| `data/wm_eval/wm_eval_<env>_k30_bc25k/` | Sim task-policy rollout test sets (h5 and latents) |

| Dataset | What it is |
|---|---|
| `single_<env>_play_{prehensile,non_prehensile}` | Sim human play |
| `single_<env>_play_demo(_img)` | Sim task demonstrations |
| `auto_<env>_1h` | Sim auto-play from `iap_<env>_h2` (about 16 h; the "1h" is per play file) |
| `auto_mug_2h` | Mug auto-play from `iap_mug_h4` |
| `play_stir_prehensile`, `play_stir_prehensile_2` | Stir human play, 1 h each |
| `auto_stir_P1h` | Stir auto-play from `iap_stir_h1` |
| `stir_demo`, `stir_demo_rollout` | Stir demonstrations, and task-policy rollouts recorded on the robot |

Real-robot auto-play collection is not part of this release; the Stir auto-play data is included.

## Code

| Directory | Contents |
|---|---|
| `autoencoder/` | DC-AE fine-tuning |
| `data_prep/` | Raw recordings to h5, latent encoding, image indexing |
| `policy/` | Diffusion policy (ResNet-18 + DiT), used for both IAP and task policies |
| `sim/` | Simulation rollouts: auto-play collection, task-policy test sets |
| `world_model/` | Latent diffusion world model: training, evaluation, visualization |
| `planning/` | Best-of-N planning with the world model |
| `analysis/` | Motion analysis, figures and tables |
| `xdof_sim/` | Trimmed copy of the MuJoCo simulator for the bimanual YAM setup |
| `configs/`, `scripts/` | Configs and run scripts for every experiment in the paper |

## Notes

- The prediction-quality evaluations are seeded. With the released checkpoints and data they
  reproduce the paper's numbers up to floating-point differences between GPUs (at most ±1 in the
  last printed digit).
- MuJoCo's EGL renderer is not bit-deterministic, so the simulation stages vary slightly from run
  to run. These are planning (Table 4), auto-play collection and the task-policy test sets. Use the
  released test sets to compare with the paper. Retraining gives slightly different models.
- `WM_DATA_ROOT=<dir>` redirects every dataset directory in a data config to `<dir>/<name>`, and
  `WM_H5_ROOT=<dir>` does the same for h5 files.

## Citation

```bibtex
@article{zhai2026imitative,
  title   = {Imitative Autonomous Play for Robotic World Model Data Collection},
  author  = {Zhai, Albert J. and Huang, Huang and Shentu, Yide and Wu, Philipp},
  journal = {arXiv preprint arXiv:2612.29261},
  year    = {2026}
}
```

