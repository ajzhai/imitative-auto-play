#!/usr/bin/env python3
"""Train the goal-conditioned diffusion policy on pre-encoded latent sequences.

Single-GPU, native PyTorch; mirrors ``world_model/train.py`` conventions (EMA, AdamW + cosine,
AMP, wandb, checkpoint payload). Run from the repository root:

    python -m policy.train --config configs/policy/iap_mug_h2.yaml
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

import wandb
from policy.dataset import MixedGoalConditionedDataset
from policy.model import GoalConditionedDiffusionPolicy


class EMA:
    """Exponential moving average of model parameters (diffusion trains more stably with
    it; eval/checkpoints use the EMA weights). ``store``/``copy_to``/``restore`` swap EMA
    weights in for validation."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model.state_dict())
        self._backup: Dict[str, Tensor] = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                s.copy_(v)

    def store(self, model: torch.nn.Module) -> None:
        self._backup = copy.deepcopy(model.state_dict())

    def copy_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def restore(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self._backup, strict=True)
        self._backup = {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, Tensor) else v)
        for k, v in batch.items()
    }


def build_datasets(data_cfg: dict, seed: int, use_goal: bool = True,
                   proprio_history: int = 1, proprio_history_stride: int = 1):
    in_memory = bool(data_cfg.get("in_memory", False))
    # ``obs_mode`` swaps ONLY the observation source: both modes go through the same
    # ``from_config``, so splits and the sampled (episode, t, goal) stream are identical.
    obs_mode = str(data_cfg.get("obs_mode", "latent"))
    if obs_mode not in ("latent", "image"):
        raise ValueError(f"data.obs_mode must be 'latent' or 'image', got {obs_mode!r}")
    common = dict(
        cameras=list(data_cfg["cameras"]),
        action_horizon=int(data_cfg["action_horizon"]),
        min_k=int(data_cfg["min_k"]),
        max_k=int(data_cfg["max_k"]),
        frameskip=int(data_cfg.get("frameskip", 1)),
        action_keys=list(data_cfg["action_keys"]) if data_cfg.get("action_keys") else None,
        proprio_keys=list(data_cfg["proprio_keys"]) if data_cfg.get("proprio_keys") else None,
        max_dt_ratio=(float(data_cfg["max_dt_ratio"]) if data_cfg.get("max_dt_ratio") else None),
        # Derived from model.use_goal so the data and the policy cannot disagree: an
        # unconditional policy never reads a goal observation in the first place.
        load_goal=use_goal,
        # Derived from model.proprio_history so the item shape always matches the projection.
        proprio_history=proprio_history,
        proprio_history_stride=proprio_history_stride,
        seed=seed,
        in_memory=in_memory,
    )
    if obs_mode == "image":
        from policy.image_dataset import GoalConditionedImageDataset  # lazy: keeps h5py/PIL out of
        common["sub_cls"] = GoalConditionedImageDataset           # latent runs
        common["sub_kwargs"] = {"require_local": bool(data_cfg.get("require_local", True))}
    val_on_train = bool(data_cfg.get("val_on_train", False))
    mode = "into RAM" if in_memory else "on-disk (lazy reads, low RAM)"
    print(f"[bc] building TRAIN dataset [{mode}] from {data_cfg['mixture_config']} ...", flush=True)
    train_set = MixedGoalConditionedDataset.from_config(
        data_cfg["mixture_config"], split="train", val_on_train=val_on_train, **common
    )
    print(f"[bc] building VAL dataset [{mode}] ...", flush=True)
    # ``allow_empty`` -> ``None`` when the mixture holds nothing out (every file at
    # ``val_episodes: 0``), which is a legitimate choice when training on all of a small session.
    # The run then skips validation entirely rather than reporting a loss over an empty loader.
    val_set = MixedGoalConditionedDataset.from_config(
        data_cfg["mixture_config"], split="val", val_on_train=val_on_train,
        allow_empty=True, **common
    )
    return train_set, val_set


# Sentinel: "caller passed no norm_stats override" (distinct from an explicit ``None``,
# which means "inherit a checkpoint that trained without normalization").
_INHERIT = object()


def build_model(model_cfg: dict, data_cfg: dict, dataset, norm_stats_override=_INHERIT):
    """Build the policy and return ``(model, model_args)`` (full constructor spec, so the
    model rebuilds exactly at eval time). ``norm_stats_override`` (fine-tune): used verbatim
    instead of the dataset's stats, ignoring ``model.normalize`` (the weights were trained
    for that exact normalization)."""
    if norm_stats_override is not _INHERIT:
        norm_stats = norm_stats_override
    elif bool(model_cfg.get("normalize", True)):
        norm_stats = dataset.norm_stats
        if norm_stats is None:
            raise ValueError(
                "model.normalize is true but the dataset has no normalization stats. "
                "Re-run data_prep/preprocess_latents.py on each data directory to write "
                "stats.json, or set model.normalize: false."
            )
        if bool(model_cfg.get("action_relative", False)):
            # Anchored offsets have their own (much smaller) scale, measured on the train split.
            print("[bc] measuring chunk-anchored action-delta stats ...", flush=True)
            norm_stats = {**norm_stats, **dataset.action_delta_stats()}
            std = norm_stats["action_delta_std"]
            print(f"[bc] action-delta std: min {min(std):.4f} max {max(std):.4f} "
                  f"(absolute action std: min {min(norm_stats['action_std']):.4f} "
                  f"max {max(norm_stats['action_std']):.4f})", flush=True)
    else:
        norm_stats = None
    image_encoder = model_cfg.get("image_encoder")
    if (image_encoder is None) != (dataset.latent_shape is not None):
        raise ValueError(
            f"data.obs_mode and model.image_encoder disagree: the dataset yields "
            f"{'raw images' if dataset.latent_shape is None else 'DC-AE latents'} but "
            f"model.image_encoder is {'set' if image_encoder else 'unset'}. An image dataset needs "
            f"model.image_encoder, and a latent dataset must not have it."
        )
    model_args = dict(
        latent_shape=tuple(dataset.latent_shape) if dataset.latent_shape is not None else None,
        num_views=dataset.num_views,
        proprio_dim=dataset.proprio_dim,
        action_dim=dataset.action_dim,
        action_horizon=int(data_cfg["action_horizon"]),
        d_model=int(model_cfg.get("d_model", 768)),
        depth=int(model_cfg.get("depth", 12)),
        heads=int(model_cfg.get("heads", 12)),
        mlp_dim=int(model_cfg.get("mlp_dim", 3072)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        num_train_timesteps=int(model_cfg.get("num_train_timesteps", 100)),
        beta_schedule=str(model_cfg.get("beta_schedule", "squaredcos_cap_v2")),
        prediction_type=str(model_cfg.get("prediction_type", "epsilon")),
        clip_sample=bool(model_cfg.get("clip_sample", False)),
        num_inference_steps=int(model_cfg.get("num_inference_steps", 16)),
        use_proprio=bool(model_cfg.get("use_proprio", True)),
        # H past proprio frames (stride apart) through the same single token; 1 = current only.
        proprio_history=int(model_cfg.get("proprio_history", 1)),
        proprio_history_stride=int(model_cfg.get("proprio_history_stride", 1)),
        # false -> plain BC: the policy sees only the current observation, never a goal.
        use_goal=bool(model_cfg.get("use_goal", True)),
        # true -> also condition on k = frames to the goal (the dataset already ships goal_dt).
        use_goal_dt=bool(model_cfg.get("use_goal_dt", False)),
        # Chunk-anchored relative actions: predict offsets from the current proprio instead of
        # absolute joint positions. ``absolute_dims`` opts dims out (e.g. the grippers).
        action_relative=bool(model_cfg.get("action_relative", False)),
        absolute_dims=model_cfg.get("absolute_dims"),
        # Raw-image observations: a pretrained timm backbone inside the policy, in place of the
        # stored DC-AE latents. Architecture only — pretrained weights are loaded once in main().
        image_encoder=image_encoder,
        cameras=list(data_cfg["cameras"]),
        norm_stats=norm_stats,
    )
    return GoalConditionedDiffusionPolicy(**model_args), model_args


@torch.no_grad()
def validate(model, ema, val_loader, device, max_batches: int) -> Dict[str, float]:
    model.eval()
    if ema is not None:
        ema.store(model)
        ema.copy_to(model)
    total, n = 0.0, 0
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        total += float(model(to_device(batch, device))["loss"])
        n += 1
    if ema is not None:
        ema.restore(model)
    model.train()
    return {"val/loss": total / max(n, 1)}


def run_training(model, model_args: dict, train_loader, val_loader, train_cfg: dict,
                 wandb_cfg: dict, full_cfg: dict, device, start_step: int = 0,
                 resume_ckpt=None) -> None:
    """Shared AdamW + cosine + AMP + EMA loop over ``model(batch)["loss"]`` with periodic wandb
    logging, validation (skipped entirely when ``val_loader`` is ``None`` — a mixture that holds
    nothing out), and checkpointing (payload ``step/model/model_args/optimizer/scaler/config``
    [+ ``ema``/``scheduler``]). The model is already built and its weights loaded (fresh for
    fine-tune, restored for resume); ``resume_ckpt`` (optional) restores optimizer/scheduler/scaler/
    EMA and ``start_step`` continues the counter. Used by ``train_bc``."""
    max_steps = int(train_cfg["max_steps"])
    # A freshly initialized diffusion head at the full LR would wreck pretrained visual features,
    # so the backbone gets its own (smaller) group. With no backbone this is exactly one group
    # holding the same parameters in the same order at the same LR as before.
    lr = float(train_cfg.get("lr", 1e-4))
    enc_scale = float(train_cfg.get("encoder_lr_scale", 0.1))
    enc = [p for n, p in model.named_parameters() if n.startswith("obs_encoder.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters()
            if not n.startswith("obs_encoder.") and p.requires_grad]
    groups = [{"params": rest, "lr": lr}]
    if enc:
        groups.append({"params": enc, "lr": lr * enc_scale})
        print(f"[bc] optimizer: {sum(p.numel() for p in rest)/1e6:.1f}M policy params @ lr={lr:g}, "
              f"{sum(p.numel() for p in enc)/1e6:.1f}M backbone params @ lr={lr*enc_scale:g}",
              flush=True)
    optimizer = AdamW(groups, weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    scheduler = None
    if train_cfg.get("lr_schedule", "none") == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=max_steps,
                                      eta_min=float(train_cfg.get("lr_min", 1e-6)))
    use_amp = bool(train_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    ema = EMA(model, float(train_cfg["ema_decay"])) if "ema_decay" in train_cfg else None
    if resume_ckpt is not None:  # continue a run: restore optimizer/scheduler/scaler/EMA state
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        if scheduler is not None and resume_ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
        if resume_ckpt.get("scaler") is not None:
            scaler.load_state_dict(resume_ckpt["scaler"])
        if ema is not None and resume_ckpt.get("ema") is not None:
            ema.shadow = resume_ckpt["ema"]

    checkpoint_dir = Path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    wandb_mode = wandb_cfg.get("mode", "online")
    print(f"[bc] initializing wandb (mode={wandb_mode}) ...", flush=True)
    wandb.init(project=wandb_cfg.get("project", "imitative-auto-play"), name=wandb_cfg.get("run_name", "bc"),
               mode=wandb_mode, config=full_cfg)
    print(f"[bc] starting training loop for {max_steps} steps (from {start_step}) ...", flush=True)

    log_freq = int(train_cfg.get("log_freq", 50))
    val_freq = int(train_cfg.get("val_freq", 5000))
    val_batches = int(train_cfg.get("val_batches", 50))
    checkpoint_freq = int(train_cfg.get("checkpoint_freq", 20000))

    def save_checkpoint(step: int, path: Path) -> None:
        payload = {"step": step, "model": model.state_dict(), "model_args": model_args,
                   "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                   "config": full_cfg}
        if ema is not None:
            payload["ema"] = ema.shadow
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, path)

    model.train()
    step = start_step
    done = False
    # Rolling per-step timing: t_data = blocked waiting on the dataloader; t_compute =
    # forward + backward + optimizer step. since = steps since the last log.
    t_data = t_compute = 0.0
    since = 0
    t_mark = time.perf_counter()
    while not done:
        for batch in train_loader:
            t_got = time.perf_counter()
            t_data += t_got - t_mark
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = model(batch)["loss"]
            scaler.scale(loss).backward()
            gnorm = float("nan")
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                # Keep the pre-clip norm: attaching a vision backbone roughly doubles the
                # parameter count and its gradients dominate, so a threshold tuned for the bare
                # policy can end up clipping every step and quietly overriding the LR schedule.
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(model)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_mark = time.perf_counter()
            t_compute += t_mark - t_got
            since += 1

            if step % log_freq == 0:
                lr = optimizer.param_groups[0]["lr"]
                tl = float(loss.detach())
                data_ms, compute_ms = 1000 * t_data / since, 1000 * t_compute / since
                metrics = {"train/loss": tl, "lr": lr, "perf/data_ms": data_ms,
                           "perf/compute_ms": compute_ms, "train/grad_norm": gnorm}
                if device.type == "cuda":
                    metrics["perf/gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                wandb.log(metrics, step=step)
                mem = f" mem {metrics['perf/gpu_mem_gb']:.1f}G" if "perf/gpu_mem_gb" in metrics else ""
                print(f"step {step}/{max_steps} loss {tl:.4f} gnorm {gnorm:.2f} "
                      f"| data {data_ms:.0f}ms compute {compute_ms:.0f}ms{mem}", flush=True)
                t_data = t_compute = 0.0
                since = 0

            if val_loader is not None and step > 0 and step % val_freq == 0:
                metrics = validate(model, ema, val_loader, device, val_batches)
                wandb.log(metrics, step=step)
                print(f"step {step} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)

            if step > 0 and step % checkpoint_freq == 0:
                save_checkpoint(step, checkpoint_dir / f"step_{step}.pt")
                save_checkpoint(step, checkpoint_dir / "latest.pt")

            step += 1
            if step >= max_steps:
                done = True
                break

    save_checkpoint(step, checkpoint_dir / f"step_{step}.pt")
    save_checkpoint(step, checkpoint_dir / "latest.pt")
    wandb.finish()
    print("Training complete.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the goal-conditioned diffusion policy.")
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg, model_cfg, train_cfg = cfg["data"], cfg.get("model", {}), cfg["train"]
    wandb_cfg = cfg.get("wandb", {})
    device = torch.device(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    use_goal = bool(model_cfg.get("use_goal", True))
    p_hist = int(model_cfg.get("proprio_history", 1))
    p_stride = int(model_cfg.get("proprio_history_stride", 1))
    train_set, val_set = build_datasets(data_cfg, seed, use_goal=use_goal,
                                        proprio_history=p_hist, proprio_history_stride=p_stride)
    print(f"Train items: {len(train_set)} | "
          f"{'Val items: %d' % len(val_set) if val_set is not None else 'NO VALIDATION SPLIT'}"
          f"{'' if use_goal else ' | UNCONDITIONAL (no goal observation)'}"
          f"{'' if p_hist == 1 else f' | proprio history {p_hist} frames, stride {p_stride}'}"
          f"{' | conditioned on k (goal distance)' if model_cfg.get('use_goal_dt') else ''}",
          flush=True)

    num_workers = int(train_cfg.get("num_workers", 8))
    loader_kwargs = dict(
        batch_size=int(train_cfg["batch_size"]),
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        # Image batches are ~100x the bytes of latent ones (116 MB vs 1.2 MB at batch 128), so a
        # deep prefetch queue would hold tens of GB of RAM away from the page cache the h5 reads
        # depend on. Validation gets its own small pool: it only ever pulls ``val_batches``.
        loader_kwargs["prefetch_factor"] = int(train_cfg.get("prefetch_factor",
                                                             2 if train_set.latent_shape is None else 4))
    val_kwargs = dict(loader_kwargs)
    if num_workers > 0 and train_set.latent_shape is None:
        val_kwargs.update(num_workers=min(4, num_workers), persistent_workers=False,
                          prefetch_factor=2)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = (DataLoader(val_set, shuffle=False, drop_last=False, **val_kwargs)
                  if val_set is not None else None)

    # ``resume`` (continue: weights + optimizer + step) and ``finetune`` (new run: inherit
    # only weights + norm_stats) are mutually exclusive.
    resume_path = train_cfg.get("resume")
    finetune_path = train_cfg.get("finetune")
    if resume_path and finetune_path:
        raise ValueError("set only one of train.resume / train.finetune, not both.")

    finetune_ckpt = None
    norm_stats_override = _INHERIT
    if finetune_path:
        print(f"[bc] fine-tuning from {finetune_path}: loading checkpoint ...", flush=True)
        finetune_ckpt = torch.load(finetune_path, map_location=device, weights_only=False)
        norm_stats_override = finetune_ckpt["model_args"].get("norm_stats")

    model, model_args = build_model(model_cfg, data_cfg, train_set, norm_stats_override=norm_stats_override)
    if model.obs_encoder is not None and not (resume_path or finetune_path):
        # Fresh run only: resume/finetune restore the (already fine-tuned) weights from a
        # checkpoint, and rebuilding a policy at eval time must never touch the network.
        spec = model_args["image_encoder"]
        print(f"[bc] loading pretrained backbone {spec['name']!r} ...", flush=True)
        model.obs_encoder.load_pretrained()
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if model.obs_encoder is not None:
        n_enc = sum(p.numel() for p in model.obs_encoder.parameters())
        print(f"GoalConditionedDiffusionPolicy params: {n_params/1e6:.1f}M "
              f"({n_enc/1e6:.1f}M {model_args['image_encoder']['name']} backbone + "
              f"{(n_params-n_enc)/1e6:.1f}M policy) | obs {model.obs_mode}, "
              f"feature grid {model.obs_encoder.feat_shape}", flush=True)
    else:
        print(f"GoalConditionedDiffusionPolicy params: {n_params/1e6:.1f}M", flush=True)

    if finetune_path:
        model.load_state_dict(finetune_ckpt["model"])
        kind = "with" if norm_stats_override is not None else "without"
        print(f"[bc] loaded fine-tune weights ({kind} inherited norm_stats); fresh "
              f"optimizer / scheduler / EMA, starting at step 0.", flush=True)

    start_step, resume_ckpt = 0, None
    if resume_path:
        print(f"[bc] resuming from checkpoint {resume_path} ...", flush=True)
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model"])
        start_step = int(resume_ckpt["step"])
        print(f"[bc] resumed at step {start_step}", flush=True)

    run_training(model, model_args, train_loader, val_loader, train_cfg, wandb_cfg, cfg, device,
                 start_step=start_step, resume_ckpt=resume_ckpt)


if __name__ == "__main__":
    main()
