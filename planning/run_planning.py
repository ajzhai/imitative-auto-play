#!/usr/bin/env python3
"""Closed-loop sim eval of the hybrid controller: BC proposal + world-model CEM refinement.

The goal-conditioned BC policy proposes an action chunk; CEM then refines it locally against the
world model's predicted distance-to-goal. Same pipeline/metrics/videos as a plain CEM planner (it
reuses ``HybridController``, a ``CEMPlanner`` subclass) — including the per-iteration imagined
rollouts plus an extra ``iterBC_proposal.mp4`` baseline. This entrypoint just loads both models
(reusing ``policy.load.load_policy`` and ``planning.loaders.load_wm``) and builds the controller.

    MUJOCO_GL=egl python -m planning.run_planning --config configs/planning/mug.yaml --repeats 5
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import torch
import yaml

from sim.eval_common import add_parallel_args, maybe_launch_shards, run_eval, run_repeats
from planning.loaders import load_reward, load_wm
from policy.load import load_policy
from planning.hybrid import HybridController


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid (BC + CEM) visual-MPC sim eval.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--no-viser", action="store_true", help="skip the interactive viewer")
    parser.add_argument("--limit", type=int, default=None,
                        help="roll out only the first N selected episodes (testing); RNG selection unchanged")
    parser.add_argument("--distance", type=str, default=None,
                        help="override planning.distance (e.g. reward); appends a _<distance> suffix to output_dir")
    parser.add_argument("--reward-checkpoint", type=str, default=None,
                        help="override reward_checkpoint (model used for the reward/blend objective + plots)")
    parser.add_argument("--wm-checkpoint", type=str, default=None, help="override wm_checkpoint")
    parser.add_argument("--bc-checkpoint", type=str, default=None, help="override bc_checkpoint")
    parser.add_argument("--output-dir", type=str, default=None, help="override output_dir")
    parser.add_argument("--no-gripper-coherent", action="store_true",
                        help="disable the gripper-coherence fix (per-step gripper noise); appends _gjitter to output_dir")
    parser.add_argument("--bc-noise-right", type=float, default=None,
                        help="override planning.bc_noise_right; appends _bcr<val> to output_dir")
    parser.add_argument("--split", choices=["val", "train", "all"], default=None,
                        help="episode split to evaluate (default: cfg.eval_split or 'val'); "
                             "non-val appends a _<split> suffix to output_dir")
    parser.add_argument("--repeats", type=int, default=1,
                        help="run the eval N times with IDENTICAL episodes (same seed) but different "
                             "diffusion samples (torch seed varied per run) -> run_NN/ + spread.json")
    add_parallel_args(parser)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.limit is not None:
        cfg["max_rollouts"] = args.limit
    if args.reward_checkpoint is not None:
        cfg["reward_checkpoint"] = args.reward_checkpoint
    if args.wm_checkpoint is not None:
        cfg["wm_checkpoint"] = args.wm_checkpoint
    if args.output_dir is not None:  # before the suffix-appending overrides below
        cfg["output_dir"] = args.output_dir
    if args.bc_checkpoint is not None:
        cfg["bc_checkpoint"] = args.bc_checkpoint
    if args.bc_noise_right is not None:
        cfg.setdefault("planning", {})["bc_noise_right"] = args.bc_noise_right
        cfg["output_dir"] = f"{cfg['output_dir']}_bcr{args.bc_noise_right}"
    if args.no_gripper_coherent:  # A/B: revert to per-step gripper jitter, separate output dir
        cfg.setdefault("planning", {})["gripper_coherent"] = False
        cfg["output_dir"] = f"{cfg['output_dir']}_gjitter"
    if args.distance is not None:  # write to a sibling dir so the base run isn't clobbered
        cfg.setdefault("planning", {})["distance"] = args.distance
        cfg["output_dir"] = f"{cfg['output_dir']}_{args.distance}"
    if args.split is not None:
        cfg["eval_split"] = args.split
        if args.split != "val":
            cfg["output_dir"] = f"{cfg['output_dir']}_{args.split}"

    # --repeats runs sequentially on one device (spread is a diagnostic); it bypasses --gpus sharding.
    if args.repeats <= 1 and maybe_launch_shards(cfg, args):  # multi-GPU: relaunch per-GPU on the (now-final) output_dir
        return
    device = torch.device(args.device or cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(cfg.get("seed", 0)))
    pcfg = cfg.get("planning", {})

    # Either observation mode works: the BC policy only ever sees the OBSERVED render (and the goal
    # render), never a world-model prediction -- the WM is used only to score candidate actions.
    policy = load_policy(cfg["bc_checkpoint"], device)
    wm = load_wm(cfg["wm_checkpoint"], device, pcfg.get("dyn_infer_steps"))
    # World-model context conditioning, identical to eval_planner (see its docstring): keep
    # stabilization_level nonzero (matches training) but feed clean observed context latents.
    wm.scheduler.stabilization_level = int(pcfg.get("stabilization_level", 15))
    wm.noise_context_at_inference = bool(pcfg.get("wm_noise_context", False))
    print(f"[eval] WM context: stabilization_level={wm.scheduler.stabilization_level} "
          f"noise_context={wm.noise_context_at_inference}", flush=True)
    # Optional learned reward model, plotted alongside the distance metrics in the imagined videos.
    reward_model = load_reward(cfg["reward_checkpoint"], device) if cfg.get("reward_checkpoint") else None

    def make_controller(cfg, aes, device, mujoco_cams, env):
        return HybridController(
            policy, wm, aes, device, mujoco_cams, list(env._gripper_indices),
            reward_model=reward_model,
            num_inference_steps=int(cfg.get("num_inference_steps", 16)),
            bc_population=bool(pcfg.get("bc_population", False)),
            bc_noise=float(pcfg.get("bc_noise", 0.0)),
            bc_noise_left=(float(pcfg["bc_noise_left"]) if "bc_noise_left" in pcfg else None),
            bc_noise_right=(float(pcfg["bc_noise_right"]) if "bc_noise_right" in pcfg else None),
            horizon=int(pcfg.get("horizon", 15)),
            distance=str(pcfg.get("distance", "latent")),
            cost_agg=str(pcfg.get("cost_agg", "terminal")),
            reward_weight=float(pcfg.get("reward_weight", 50.0)),
            gate_threshold=float(pcfg.get("gate_threshold", 40.0)),
            gate_bonus=float(pcfg.get("gate_bonus", -100.0)),
            elite_reduce=str(pcfg.get("elite_reduce", "mean")),
            pop_reseed=str(pcfg.get("pop_reseed", "elite")),
            n_samples=int(pcfg.get("n_samples", 256)),
            n_iters=int(pcfg.get("n_iters", 3)),
            n_elites=int(pcfg.get("n_elites", 32)),
            init_sigma=float(pcfg.get("init_sigma", 0.5)),
            init_sigma_left=(float(pcfg["init_sigma_left"]) if "init_sigma_left" in pcfg else None),
            init_sigma_right=(float(pcfg["init_sigma_right"]) if "init_sigma_right" in pcfg else None),
            sigma_floor=float(pcfg.get("sigma_floor", 0.1)),
            momentum=float(pcfg.get("momentum", 0.0)),
            smooth=float(pcfg.get("smooth", 0.5)),
            batch_size=int(pcfg.get("batch_size", 128)),
            n_exec=int(cfg["n_exec"]),
            jpeg_quality=int(cfg.get("jpeg_quality", 95)),
            save_intermediate=bool(pcfg.get("save_intermediate", False)),
            intermediate_fps=int(pcfg.get("intermediate_fps", 30)),
            gripper_coherent=bool(pcfg.get("gripper_coherent", True)),
        )

    if args.repeats > 1:
        run_repeats(cfg, make_controller, args.repeats, no_viser=args.no_viser, device=device,
                    policy_cameras=policy.cameras)
    else:
        run_eval(cfg, make_controller, no_viser=args.no_viser,
                 shard=args.shard, num_shards=args.num_shards, device=device,
                 policy_cameras=policy.cameras)


if __name__ == "__main__":
    main()
