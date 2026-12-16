#!/usr/bin/env python3
"""Train GenerativeWorldModel (GWM) on pre-encoded latent sequences (native PyTorch).

GWM is the diffusion sibling of MultiViewWorldModel (``model.variant``: "ddim", the
default, is standard v-prediction diffusion with DDIM sampling; "ctm" is the legacy
Consistency-Trajectory-Model). Training mirrors ``train.py`` but optimizes the
fused-SNR-weighted diffusion loss and maintains an EMA of the weights (used for
validation and saved for visualization).

    python -m world_model.train --config configs/world_model/mug_h2.yaml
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
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import wandb
from world_model.latent_sequence_dataset import MixedLatentSequenceDataset
from world_model.distributed import (
    barrier,
    cleanup_distributed,
    is_main,
    rank0_print,
    setup_distributed,
)
from world_model.generative_world_model import GenerativeWorldModel


class EMA:
    """Exponential moving average of model parameters (diffusion training is noisy
    without it). ``store``/``copy_to``/``restore`` swap EMA weights in for eval/viz."""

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


def build_datasets(data_cfg: dict, seed: int):
    in_memory = bool(data_cfg.get("in_memory", True))
    common = dict(
        cameras=list(data_cfg["cameras"]),
        num_hist=int(data_cfg["num_hist"]),
        num_pred=int(data_cfg["num_pred"]),
        frameskip=int(data_cfg["frameskip"]),
        seed=seed,
        in_memory=in_memory,
        action_keys=list(data_cfg["action_keys"]) if data_cfg.get("action_keys") else None,
        proprio_keys=list(data_cfg["proprio_keys"]) if data_cfg.get("proprio_keys") else None,
        max_dt_ratio=(
            float(data_cfg["max_dt_ratio"]) if data_cfg.get("max_dt_ratio") else None
        ),
    )
    val_on_train = bool(data_cfg.get("val_on_train", False))
    mode = "into RAM" if in_memory else "on-disk (lazy reads, low RAM)"
    print(
        f"[train] building TRAIN dataset [{mode}] from {data_cfg['mixture_config']} ...",
        flush=True,
    )
    train_set = MixedLatentSequenceDataset.from_config(
        data_cfg["mixture_config"], split="train", val_on_train=val_on_train, **common
    )
    print(f"[train] building VAL dataset [{mode}] ...", flush=True)
    val_set = MixedLatentSequenceDataset.from_config(
        data_cfg["mixture_config"], split="val", val_on_train=val_on_train, **common
    )
    return train_set, val_set


# Sentinel: "caller passed no norm_stats override" (distinct from an explicit ``None``,
# which means "inherit a checkpoint that trained without normalization").
_INHERIT = object()


def build_model(model_cfg: dict, data_cfg: dict, dataset, norm_stats_override=_INHERIT):
    """Build GWM and return ``(model, model_args)`` (the full constructor spec, so the
    model can be rebuilt exactly at eval/viz time).

    ``norm_stats_override`` (fine-tune): when given, it is used verbatim (a stats dict or
    ``None``) instead of the dataset's stats, and the ``model.normalize`` flag is ignored
    — the weights were trained for that exact normalization, so we keep it.

    ``model.variant`` defaults to "ddim" here (fresh runs); the constructor's own default
    stays "ctm" so checkpoints predating the key rebuild unchanged from their model_args."""
    if norm_stats_override is not _INHERIT:
        norm_stats = norm_stats_override
    elif bool(model_cfg.get("normalize", True)):
        norm_stats = dataset.norm_stats
        if norm_stats is None:
            raise ValueError(
                "model.normalize is true but the dataset has no normalization stats. "
                "Re-run data_prep/preprocess_latents.py on each data directory to write "
                "stats.json (existing latents are skipped — only stats are computed), "
                "or set model.normalize: false."
            )
    else:
        norm_stats = None
    model_args = dict(
        latent_shape=tuple(dataset.latent_shape),
        num_views=dataset.num_views,
        proprio_dim=dataset.proprio_dim,
        effective_action_dim=dataset.effective_action_dim,
        num_hist=int(data_cfg["num_hist"]),
        num_pred=int(data_cfg["num_pred"]),
        visual_dim=int(model_cfg.get("visual_dim", 256)),
        proprio_emb_dim=int(model_cfg.get("proprio_emb_dim", 64)),
        action_cond_dim=int(model_cfg.get("action_cond_dim", 128)),
        noise_emb_dim=int(model_cfg.get("noise_emb_dim", 128)),
        patch=int(model_cfg.get("patch", 1)),
        depth=int(model_cfg.get("depth", 8)),
        heads=int(model_cfg.get("heads", 8)),
        mlp_dim=int(model_cfg.get("mlp_dim", 1024)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        proprio_weight=float(model_cfg.get("proprio_weight", 1.0)),
        variant=str(model_cfg.get("variant", "ddim")),
        timesteps=int(model_cfg.get("timesteps", 1000)),
        beta_schedule=str(model_cfg.get("beta_schedule", "sigmoid")),
        snr_clip=float(model_cfg.get("snr_clip", 5.0)),
        cum_snr_decay=float(model_cfg.get("cum_snr_decay", 0.96)),
        clip_noise=float(model_cfg.get("clip_noise", 6.0)),
        stabilization_level=int(model_cfg.get("stabilization_level", 15)),
        prev_frame_noise_scale=float(model_cfg.get("prev_frame_noise_scale", 0.1)),
        dyn_infer_steps=int(model_cfg.get("dyn_infer_steps", 1)),
        sampling_strategy=str(model_cfg.get("sampling_strategy", "uniform")),
        last_frame_loss_only=bool(model_cfg.get("last_frame_loss_only", False)),
        proprio_delta=bool(model_cfg.get("proprio_delta", False)),
        noise_context_at_inference=bool(model_cfg.get("noise_context_at_inference", True)),
        norm_stats=norm_stats,
    )
    return GenerativeWorldModel(**model_args), model_args


@torch.no_grad()
def validate(model, ema, val_loader, device, max_batches: int) -> Dict[str, float]:
    model.eval()
    if ema is not None:
        ema.store(model)
        ema.copy_to(model)
    sums: Dict[str, float] = {}
    n = 0
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        out = model(to_device(batch, device))
        for k in ("loss", "visual_loss", "proprio_loss"):
            sums[k] = sums.get(k, 0.0) + float(out[k])
        n += 1
    if ema is not None:
        ema.restore(model)
    model.train()
    return {f"val/{k}": v / max(n, 1) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GenerativeWorldModel (GWM).")
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg, model_cfg, train_cfg = cfg["data"], cfg.get("model", {}), cfg["train"]
    wandb_cfg = cfg.get("wandb", {})

    # Multi-GPU (DDP) when launched under torchrun with WORLD_SIZE > 1; otherwise a
    # single-process no-op. Each rank gets a distinct seed so the dataset's per-worker
    # RNG (which ignores the sample index) draws different clips on every rank.
    device, rank, world_size = setup_distributed()
    if world_size == 1:
        device = torch.device(train_cfg.get("device", device))
    seed = int(cfg.get("seed", 42))
    set_seed(seed + rank)

    train_set, val_set = build_datasets(data_cfg, seed)
    rank0_print(f"Train clips: {len(train_set)} | Val clips: {len(val_set)}", flush=True)

    num_workers = int(train_cfg.get("num_workers", 8))
    loader_kwargs = dict(
        batch_size=int(train_cfg["batch_size"]),
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
    # DDP: shard the epoch across ranks via DistributedSampler (data *content* still
    # comes from the per-rank RNG above; the sampler just balances epoch length).
    train_sampler = (
        DistributedSampler(train_set, num_replicas=world_size, rank=rank,
                           shuffle=True, seed=seed, drop_last=True)
        if world_size > 1 else None
    )
    train_loader = DataLoader(
        train_set, shuffle=(train_sampler is None), sampler=train_sampler,
        drop_last=True, **loader_kwargs,
    )
    # Validation runs on rank 0 only, so its loader stays a plain (unsharded) loader —
    # and it does *not* reuse ``loader_kwargs``. Persistent workers there would keep
    # ``num_workers`` extra processes alive for the whole run to serve one short pass
    # every ``val_freq`` steps; with on-disk (memory-mapped) latents each of those
    # processes also faults in its own mapping of the .npy files, so their resident set
    # grows toward the dataset size and never shrinks. Spawning them per validation
    # costs a fork every ``val_freq`` steps and releases the mappings afterwards.
    val_workers = min(2, num_workers)
    val_kwargs = dict(
        batch_size=int(train_cfg["batch_size"]),
        num_workers=val_workers,
        pin_memory=(device.type == "cuda"),
    )
    if val_workers > 0:
        val_kwargs["prefetch_factor"] = 2
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **val_kwargs)

    # ``resume`` (continue a run: weights + optimizer + step) and ``finetune`` (new run:
    # inherit only weights + norm_stats, fresh everything else) are mutually exclusive.
    resume_path = train_cfg.get("resume")
    finetune_path = train_cfg.get("finetune")
    if resume_path and finetune_path:
        raise ValueError("set only one of train.resume / train.finetune, not both.")

    # Fine-tune: load the checkpoint up front so the model is built with *its* norm_stats
    # (the weights expect that normalization; the new dataset's stats would be wrong).
    finetune_ckpt = None
    norm_stats_override = _INHERIT
    if finetune_path:
        rank0_print(f"[train] fine-tuning from {finetune_path}: loading checkpoint ...", flush=True)
        finetune_ckpt = torch.load(finetune_path, map_location=device, weights_only=False)
        norm_stats_override = finetune_ckpt["model_args"].get("norm_stats")
    # Resume: loaded up front too (reused below) so the model can be built with the
    # checkpoint's variant.
    resume_ckpt = None
    if resume_path:
        rank0_print(f"[train] resuming from {resume_path}: loading checkpoint ...", flush=True)
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)

    # Fresh runs default to DDIM (see build_model). When the yaml is silent, resume and
    # finetune inherit the checkpoint's variant (checkpoints predating the key are "ctm"):
    # the weights only fit that architecture — the same reasoning as inherited norm_stats.
    start_ckpt = finetune_ckpt if finetune_ckpt is not None else resume_ckpt
    if start_ckpt is not None and "variant" not in model_cfg:
        model_cfg = {**model_cfg, "variant": start_ckpt["model_args"].get("variant", "ctm")}
        rank0_print(
            f"[train] model.variant not set; inheriting {model_cfg['variant']!r} from the checkpoint",
            flush=True,
        )

    model, model_args = build_model(
        model_cfg, data_cfg, train_set, norm_stats_override=norm_stats_override
    )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rank0_print(f"GenerativeWorldModel[{model_args['variant']}] params: {n_params/1e6:.1f}M", flush=True)

    # Fine-tune loads weights here (before the EMA is built, so EMA seeds from them, and
    # before the DDP wrap so all ranks start identical). strict=True: architecture from
    # the new config must match the checkpoint's.
    if finetune_path:
        model.load_state_dict(finetune_ckpt["model"])
        kind = "with" if norm_stats_override is not None else "without"
        rank0_print(
            f"[train] loaded fine-tune weights ({kind} inherited norm_stats); "
            f"fresh optimizer / scheduler / EMA, starting at step 0.",
            flush=True,
        )

    # ``raw_model`` is the unwrapped module (used for EMA, validation, and checkpoint
    # saving so state_dict keys carry no ``module.`` prefix); ``model`` is what we run
    # forward/backward through. Buffers (norm / scheduler / attn_mask) are constant, so
    # skip per-step buffer broadcast.
    raw_model = model
    if world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
        )

    max_steps = int(train_cfg["max_steps"])
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    scheduler = None
    if train_cfg.get("lr_schedule", "none") == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=max_steps, eta_min=float(train_cfg.get("lr_min", 1e-6))
        )
    use_amp = bool(train_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    ema = EMA(raw_model, float(train_cfg["ema_decay"])) if "ema_decay" in train_cfg else None

    # Optionally resume from a checkpoint (train.resume in the config). Restores model,
    # optimizer, LR schedule, AMP scaler, EMA, and the step counter; training continues
    # from the saved step. The data order is not replayed (step-based resume).
    start_step = 0
    if resume_ckpt is not None:
        ckpt = resume_ckpt
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.shadow = ckpt["ema"]
        start_step = int(ckpt["step"])
        rank0_print(f"[train] resumed at step {start_step}", flush=True)

    checkpoint_dir = Path(train_cfg["checkpoint_dir"])
    if is_main():
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # wandb on rank 0 only (other ranks never touch it).
    wandb_mode = wandb_cfg.get("mode", "online")
    if is_main():
        rank0_print(f"[train] initializing wandb (mode={wandb_mode}) ...", flush=True)
        wandb.init(
            project=wandb_cfg.get("project", "imitative-auto-play"),
            name=wandb_cfg.get("run_name", "gwm"),
            mode=wandb_mode,
            config=cfg,
        )
    rank0_print(f"[train] starting training loop for {max_steps} steps ...", flush=True)

    log_freq = int(train_cfg.get("log_freq", 50))
    val_freq = int(train_cfg.get("val_freq", 5000))
    val_batches = int(train_cfg.get("val_batches", 50))
    checkpoint_freq = int(train_cfg.get("checkpoint_freq", 20000))

    def save_checkpoint(step: int, path: Path) -> None:
        # raw_model: unwrapped weights (no DDP ``module.`` prefix), so checkpoints load
        # into a bare GenerativeWorldModel at eval/viz time.
        payload = {"step": step, "model": raw_model.state_dict(), "model_args": model_args,
                   "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                   "config": cfg}
        if ema is not None:
            payload["ema"] = ema.shadow
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, path)

    model.train()
    step = start_step
    epoch = 0
    done = False
    # Rolling per-step timing to localize a slow step: t_data = time blocked waiting on the
    # dataloader; t_compute = forward + backward (incl. DDP all-reduce) + optimizer step.
    # For a tiny model, large t_compute points at comms (NCCL); large t_data at the input
    # pipeline. since = steps accumulated since the last log (the first log covers 1 step).
    t_data = t_compute = 0.0
    since = 0
    t_mark = time.perf_counter()
    while not done:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)  # reshuffle the per-rank shard each pass
        for batch in train_loader:
            t_got = time.perf_counter()
            t_data += t_got - t_mark            # blocked waiting for this batch
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(batch)
                loss = out["loss"]
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(raw_model)
            if device.type == "cuda":
                torch.cuda.synchronize()        # drain GPU so its time lands in t_compute, not the next t_data
            t_mark = time.perf_counter()
            t_compute += t_mark - t_got
            since += 1

            if step % log_freq == 0 and is_main():
                lr = optimizer.param_groups[0]["lr"]
                tl = float(out["loss"].detach())
                vl = float(out["visual_loss"].detach())
                pl = float(out["proprio_loss"].detach())
                data_ms, compute_ms = 1000 * t_data / since, 1000 * t_compute / since
                wandb.log(
                    {"train/loss": tl, "train/visual_loss": vl, "train/proprio_loss": pl, "lr": lr,
                     "perf/data_ms": data_ms, "perf/compute_ms": compute_ms},
                    step=step,
                )
                print(
                    f"step {step}/{max_steps} loss {tl:.4f} (vis {vl:.4f} prop {pl:.4f}) "
                    f"| data {data_ms:.0f}ms compute {compute_ms:.0f}ms",
                    flush=True,
                )
                t_data = t_compute = 0.0
                since = 0

            if step > 0 and step % val_freq == 0:
                # Validate on rank 0 only (uses raw_model -> no DDP collective fires);
                # the barrier keeps the other ranks in lockstep meanwhile.
                if is_main():
                    metrics = validate(raw_model, ema, val_loader, device, val_batches)
                    wandb.log(metrics, step=step)
                    print(f"step {step} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
                barrier()

            if step > 0 and step % checkpoint_freq == 0 and is_main():
                save_checkpoint(step, checkpoint_dir / f"step_{step}.pt")
                save_checkpoint(step, checkpoint_dir / "latest.pt")

            step += 1
            if step >= max_steps:
                done = True
                break
        epoch += 1

    if is_main():
        save_checkpoint(step, checkpoint_dir / f"step_{step}.pt")
        save_checkpoint(step, checkpoint_dir / "latest.pt")
        wandb.finish()
    rank0_print("Training complete.", flush=True)
    cleanup_distributed()


if __name__ == "__main__":
    main()
