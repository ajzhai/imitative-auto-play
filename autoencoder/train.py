from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type

import lpips
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
import wandb
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

from autoencoder.hdf5_jpeg_dataset import HDF5JPEGImagePairDataset
from autoencoder.mixed_hdf5_jpeg_dataset import MixedHDF5JPEGImagePairDataset
from autoencoder.dc_ae import DCAE


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

# turn off wandb
# os.environ["WANDB_MODE"] = "disabled"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a DC-AE autoencoder on converted h5 images")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=("hdf5_jpeg", "mixed_hdf5_jpeg"),
        default="mixed_hdf5_jpeg",
        help="Which image-pair dataset loader to use.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="configs/autoencoder/sim_top.yaml",
        help="For --dataset mixed_hdf5_jpeg: the path to the YAML mixture config "
             "(see configs/autoencoder/). For --dataset hdf5_jpeg: the path to one .h5 file.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--lr-schedule",
        type=str,
        choices=("none", "cosine"),
        default="none",
        help="LR schedule. 'cosine' decays from --lr to --lr-min over --max-steps.",
    )
    parser.add_argument("--lr-min", type=float, default=1e-6, help="Final LR for cosine schedule.")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=20_000)
    parser.add_argument("--validation-freq", type=int, default=500)
    parser.add_argument("--log-freq", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-freq", type=int, default=500)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--val-episodes", type=int, default=10)
    parser.add_argument("--val-on-train", action="store_true", help="Validate on the training episodes instead of a held-out split.")
    parser.add_argument(
        "--val-size",
        type=int,
        default=1000,
        help="Optional cap on number of validation samples after episode split.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--pre-resized",
        action="store_true",
        help="Images are already resized to --image-size at conversion time; "
             "skip the resize step in DataLoader workers.",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=None,
        help="Camera names to use (hdf5_jpeg dataset only). "
             "Defaults to all cameras present in the HDF5 file.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default="imitative-auto-play")
    parser.add_argument("--run-name", type=str, default="debug")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Model args
    parser.add_argument(
        "--model",
        type=str,
        choices=("dc_ae",),
        default="dc_ae",
        help="Which AE architecture to train.",
    )
    parser.add_argument(
        "--dc-ae-model",
        type=str,
        default="mit-han-lab/dc-ae-f32c32-in-1.0-diffusers",
        help="HuggingFace model id for the DC-AE (--model dc_ae only).",
    )
    parser.add_argument(
        "--pretrained-vit",
        action="store_true",
        dest="pretrained_vit",
        help="Start from the pretrained --dc-ae-model weights (default: enabled).",
    )
    parser.add_argument(
        "--no-pretrained-vit",
        action="store_false",
        dest="pretrained_vit",
        help="Start from randomly initialized weights instead.",
    )
    parser.add_argument(
        "--latent-l2-decay",
        type=float,
        default=1e-5,
        help="Coefficient for latent bottleneck L2 penalty.",
    )
    parser.add_argument("--do-weight", action="store_true", help="Use spatially weighted MSE loss.")
    parser.add_argument("--weight-min", type=float, default=0.001, help="Lower clamp on spatial weight.")
    parser.add_argument("--weight-max", type=float, default=10.0, help="Upper clamp on spatial weight.")
    parser.add_argument("--zero-base", action="store_true", help="Zero base image.")
    parser.add_argument("--amp", action="store_true",
                        help="Run the AE forward+loss under bfloat16 autocast.")
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Load the entire image dataset into memory.",
    )
    parser.set_defaults(pretrained_vit=True)

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_image_transform(image_size: int, resize: bool = True):
    if image_size <= 0:
        raise ValueError("image_size must be > 0")

    steps = [T.ToTensor()]
    if resize:
        steps.append(T.Resize(
            (image_size, image_size),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ))
    return T.Compose(steps
    )


def normalize_for_vit(images: Tensor) -> Tensor:
    mean = IMAGENET_MEAN.to(device=images.device, dtype=images.dtype)
    std = IMAGENET_STD.to(device=images.device, dtype=images.dtype)
    return (images - mean) / std


def denormalize_from_vit(images: Tensor) -> Tensor:
    mean = IMAGENET_MEAN.to(device=images.device, dtype=images.dtype)
    std = IMAGENET_STD.to(device=images.device, dtype=images.dtype)
    return images * std + mean


def spatially_weighted_mse_loss(
    recon_vit: Tensor,
    current_img_vit: Tensor,
    base_img: Tensor,
    current_img: Tensor,
    do_weight: bool = True,
    min_weight: float = 0.001,
    max_weight: float = 10.0,
    eps: float = 1e-6,
) -> Tensor:
    """Compute MSE weighted by spatial base/current difference magnitude."""
    # Per-pixel RGB difference magnitude in image space: [B, 1, H, W].
    spatial_mag = torch.linalg.norm(base_img - current_img, ord=2, dim=1, keepdim=True)
    # Normalize weights to keep loss scale stable across samples.
    spatial_weight = spatial_mag / spatial_mag.mean(dim=(2, 3), keepdim=True).clamp(min=eps)
    # Clamp weights to avoid zeros or unstably large values.
    spatial_weight = spatial_weight.clamp(min=min_weight, max=max_weight)

    per_pixel_se = (recon_vit - current_img_vit) ** 2
    if do_weight:
        return (per_pixel_se * spatial_weight).mean()
    return per_pixel_se.mean()


def ae_forward(
    model: nn.Module,
    base_img_vit: Tensor,
    current_img_vit: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Dispatch the forward pass based on model type."""
    if isinstance(model, DCAE):
        return model(current_img_vit)
    return model(base_img_vit, current_img_vit)


def build_dataloaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    transform = make_image_transform(args.image_size, resize=not args.pre_resized)

    if args.val_episodes <= 0:
        raise ValueError("val_episodes must be > 0")
    if args.val_size is not None and args.val_size <= 0:
        raise ValueError("val_size must be > 0 when provided")

    is_mixed_hdf5_jpeg = args.dataset == "mixed_hdf5_jpeg"

    if is_mixed_hdf5_jpeg:
        # For the mixture, --data-dir is the path to the YAML mixture config.
        # The number of held-out validation episodes is set per file in the
        # config ('val_episodes'); the global --val-episodes flag is ignored.
        from_config_kwargs = {
            "val_on_train": args.val_on_train,
            "transform": transform,
            "in_memory": args.in_memory,
            "seed": args.seed,
        }
        train_set: Dataset = MixedHDF5JPEGImagePairDataset.from_config(
            args.data_dir, split="train", **from_config_kwargs
        )
        val_set: Dataset = MixedHDF5JPEGImagePairDataset.from_config(
            args.data_dir, split="val", **from_config_kwargs
        )
        print(
            "Dataset=mixed_hdf5_jpeg. Per-file held-out val split from config "
            "'val_episodes' (global --val-episodes ignored)."
        )
    else:
        data_dir_path = Path(args.data_dir)
        dataset_cls: Type[Dataset] = HDF5JPEGImagePairDataset
        common_kwargs: Dict[str, object] = {
            "data_dir": str(data_dir_path.parent),
            "name": data_dir_path.name,
            "cameras": tuple(args.cameras) if args.cameras else None,
            "transform": transform,
            "in_memory": args.in_memory,
        }
        total_episodes = HDF5JPEGImagePairDataset.count_episodes(
            data_dir=str(data_dir_path.parent), name=data_dir_path.name,
        )

        if args.val_on_train:
            train_episode_range = (0, total_episodes)
            val_episode_range = (0, total_episodes)
        else:
            val_episodes = args.val_episodes
            if val_episodes >= total_episodes:
                raise ValueError("val_episodes is too large; validation split consumes all episodes")
            train_episode_range = (0, total_episodes - val_episodes)
            val_episode_range = (total_episodes - val_episodes, total_episodes)

        train_set = dataset_cls(episode_range=train_episode_range, **common_kwargs)
        val_set = dataset_cls(episode_range=val_episode_range, **common_kwargs)
        print(
            f"Dataset={args.dataset}. Split by episode: "
            f"train episodes={train_episode_range[0]}:{train_episode_range[1]}, "
            f"val episodes={val_episode_range[0]}:{val_episode_range[1]}"
        )

    if args.val_size is not None:
        capped_val_size = min(args.val_size, len(val_set))
        rng = torch.Generator().manual_seed(args.seed)
        random_indices = torch.randperm(len(val_set), generator=rng)[:capped_val_size].tolist()
        val_set = Subset(val_set, random_indices)
    else:
        capped_val_size = len(val_set)

    print(
        f"Pair counts: {len(train_set)} training samples, {capped_val_size} validation samples"
    )

    loader_kwargs: Dict[str, object] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    # Keep workers alive across epochs and buffer more batches per worker —
    # ~17% throughput win on h5 datasets in our profiling.
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    # The mixed dataset ignores the index and draws its own random (file, pair),
    # so shuffling only costs memory: RandomSampler materializes
    # randperm(len(train_set)).tolist() — ~48 B per pair, i.e. >100 GB once a
    # mixture exceeds ~2e9 pairs.
    shuffle_train = not isinstance(train_set, MixedHDF5JPEGImagePairDataset)
    train_loader = DataLoader(
        train_set,
        shuffle=shuffle_train,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_set,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    return train_loader, val_loader


def to_device(batch: Dict[str, object], device: torch.device) -> Tuple[Tensor, Tensor]:
    base_img = batch["image1"].to(device, non_blocking=True)
    current_img = batch["image2"].to(device, non_blocking=True)
    return base_img, current_img


def build_param_groups_for_weight_decay(
    model: nn.Module,
    weight_decay: float,
) -> List[Dict[str, object]]:
    decay_params: List[Tensor] = []
    no_decay_params: List[Tensor] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_no_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "bn" in name.lower()
            or "query_tokens" in name
        )
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    if not decay_params and not no_decay_params:
        raise ValueError("No trainable parameters found for optimizer.")

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    latest_val_metrics: Dict[str, float],
    args: argparse.Namespace,
    scheduler: Optional[CosineAnnealingLR] = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "latest_val_metrics": latest_val_metrics,
        "args": vars(args),
    }
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    torch.save(payload, checkpoint_path)


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: Optional[CosineAnnealingLR] = None,
) -> Tuple[int, Dict[str, float]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    step = int(checkpoint.get("step", 0))
    latest_val_metrics = dict(checkpoint.get("latest_val_metrics", {}))
    return step, latest_val_metrics


def make_triplet_wandb_image(base_img: Tensor, current_img: Tensor, recon_img: Tensor) -> wandb.Image:
    # wandb >= 0.20 casts float arrays with a bare astype(uint8), so [0, 1] floats
    # truncate to all-zero (black). Hand it uint8 directly.
    def to_hwc_u8(img: Tensor) -> np.ndarray:
        hwc = img.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        return (hwc * 255.0).round().astype(np.uint8)

    base_hwc = to_hwc_u8(base_img)
    current_hwc = to_hwc_u8(current_img)
    recon_hwc = to_hwc_u8(recon_img)
    triplet = np.concatenate([base_hwc, current_hwc, recon_hwc], axis=1)
    return wandb.Image(triplet)


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    lpips_metric: nn.Module,
    device: torch.device,
    zero_base: bool,
    weight_min: float,
    weight_max: float,
    amp: bool,
) -> Tuple[Dict[str, float], List[wandb.Image]]:
    model.eval()

    total_mse = 0.0
    total_weighted = 0.0
    total_lpips = 0.0
    total_psnr = 0.0
    total_kl = 0.0
    total_count = 0

    logged_triplets: List[wandb.Image] = []

    for batch in val_loader:
        base_img, current_img = to_device(batch, device)
        base_img_vit = normalize_for_vit(base_img)
        current_img_vit = normalize_for_vit(current_img)
        if zero_base:
            base_img_vit = torch.zeros_like(base_img_vit)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            recon_vit, _ = ae_forward(model, base_img_vit, current_img_vit)
            batch_kl = 0.0
        recon_vit = recon_vit.float()
        recon = denormalize_from_vit(recon_vit)
        weighted_loss = spatially_weighted_mse_loss(
            recon_vit=recon_vit,
            current_img_vit=current_img_vit,
            base_img=base_img,
            current_img=current_img,
            min_weight=weight_min,
            max_weight=weight_max,
        )

        mse_per_sample = ((recon - current_img) ** 2).mean(dim=(1, 2, 3))
        batch_mse = mse_per_sample.mean().item()

        recon_lpips = recon.clamp(0.0, 1.0) * 2.0 - 1.0
        target_lpips = current_img.clamp(0.0, 1.0) * 2.0 - 1.0
        lpips_vals = lpips_metric(recon_lpips, target_lpips).view(-1)
        batch_lpips = lpips_vals.mean().item()

        batch_psnr = (10.0 * torch.log10(1.0 / mse_per_sample.clamp(min=1e-10))).mean().item()

        bsz = current_img.size(0)
        total_mse += batch_mse * bsz
        total_weighted += weighted_loss.item() * bsz
        total_lpips += batch_lpips * bsz
        total_psnr += batch_psnr * bsz
        total_kl += batch_kl * bsz
        total_count += bsz

        if len(logged_triplets) < 5:
            remaining = 5 - len(logged_triplets)
            interval = max(1, bsz // remaining)
            for i in range(0, interval * remaining, interval):
                logged_triplets.append(
                    make_triplet_wandb_image(base_img[i], current_img[i], recon[i])
                )

    metrics = {
        "val/loss": total_mse / total_count,
        "val/weighted_loss": total_weighted / total_count,
        "val/lpips": total_lpips / total_count,
        "val/psnr": total_psnr / total_count,
    }
    return metrics, logged_triplets


def main() -> None:
    args = parse_args()
    if args.max_steps <= 0:
        raise ValueError("max_steps must be > 0")
    if args.validation_freq <= 0:
        raise ValueError("validation_freq must be > 0")
    if args.log_freq <= 0:
        raise ValueError("log_freq must be > 0")
    if args.checkpoint_freq <= 0:
        raise ValueError("checkpoint_freq must be > 0")
    if args.grad_clip_norm <= 0:
        raise ValueError("grad_clip_norm must be > 0")
    if args.latent_l2_decay < 0:
        raise ValueError("latent_l2_decay must be >= 0")

    set_seed(args.seed)

    device = torch.device(args.device)
    train_loader, val_loader = build_dataloaders(args)

    model: nn.Module = DCAE(
        dc_ae_model=args.dc_ae_model,
        pretrained=args.pretrained_vit,
    ).to(device)

    param_groups = build_param_groups_for_weight_decay(
        model=model,
        weight_decay=args.weight_decay,
    )
    optimizer = AdamW(param_groups, lr=args.lr)
    scheduler: Optional[CosineAnnealingLR] = (
        CosineAnnealingLR(optimizer, T_max=args.max_steps, eta_min=args.lr_min)
        if args.lr_schedule == "cosine"
        else None
    )
    lpips_metric = lpips.LPIPS(net="vgg").to(device).eval()

    checkpoint_dir = Path(args.checkpoint_dir)
    latest_ckpt_path = checkpoint_dir / "latest.pt"

    start_step = 0
    latest_val_metrics: Dict[str, float] = {}
    if args.resume_from is not None:
        resume_path = Path(args.resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        start_step, latest_val_metrics = load_checkpoint(
            checkpoint_path=resume_path,
            model=model,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler,
        )
        print(f"Resumed from checkpoint: {resume_path} (step={start_step})")

    run = wandb.init(
        project=args.project,
        name=args.run_name,
        config=vars(args),
    )

    model.train()
    train_iter = iter(train_loader)

    for step in tqdm(range(start_step + 1, args.max_steps + 1), desc="Training", unit="step"):
        try:
            batch = next(train_iter)
        except StopIteration:
            # Restart a fresh DataLoader iterator without caching prior batches.
            train_iter = iter(train_loader)
            batch = next(train_iter)
        base_img, current_img = to_device(batch, device)
        base_img_vit = normalize_for_vit(base_img)
        current_img_vit = normalize_for_vit(current_img)
        if args.zero_base:
            base_img_vit = torch.zeros_like(base_img_vit)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
            recon, bottleneck = ae_forward(model, base_img_vit, current_img_vit)
            recon_loss = spatially_weighted_mse_loss(
                recon_vit=recon,
                current_img_vit=current_img_vit,
                base_img=base_img,
                current_img=current_img,
                do_weight=args.do_weight,
                min_weight=args.weight_min,
                max_weight=args.weight_max,
            )
            latent_l2_penalty = bottleneck.pow(2).mean()
            loss = recon_loss + args.latent_l2_decay * latent_l2_penalty
        latent_l2_norm = torch.linalg.norm(bottleneck.float(), dim=-1).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        log_payload: Dict[str, object] = {
            "train/loss": loss.item(),
            "train/recon_loss": recon_loss.item(),
            "train/latent_l2_norm": latent_l2_norm.item(),
            "train/lr": optimizer.param_groups[0]["lr"],
        }
        log_payload["train/latent_l2_penalty"] = latent_l2_penalty.item()

        if step % args.validation_freq == 0:
            val_metrics, val_triplets = validate(
                model=model,
                val_loader=val_loader,
                lpips_metric=lpips_metric,
                device=device,
                zero_base=args.zero_base,
                weight_min=args.weight_min,
                weight_max=args.weight_max,
                amp=args.amp,
            )
            latest_val_metrics = val_metrics

            log_payload.update(val_metrics)
            for i, triplet in enumerate(val_triplets, start=1):
                log_payload[f"val/examples/triplet_{i}"] = triplet

            model.train()

        wandb.log(log_payload, step=step)

        if step % args.checkpoint_freq == 0:
            step_ckpt_path = checkpoint_dir / f"step_{step}.pt"
            save_checkpoint(
                checkpoint_path=step_ckpt_path,
                model=model,
                optimizer=optimizer,
                step=step,
                latest_val_metrics=latest_val_metrics,
                args=args,
                scheduler=scheduler,
            )
            save_checkpoint(
                checkpoint_path=latest_ckpt_path,
                model=model,
                optimizer=optimizer,
                step=step,
                latest_val_metrics=latest_val_metrics,
                args=args,
                scheduler=scheduler,
            )

        if step % args.log_freq == 0:
            train_msg = (
                f"step={step} train/loss={loss.item():.6f}"
                f" train/recon_loss={recon_loss.item():.6f}"
                f" train/latent_l2_norm={latent_l2_norm.item():.6f}"
            )
            if latest_val_metrics:
                train_msg += (
                    f" val/loss={latest_val_metrics['val/loss']:.6f}"
                    f" val/weighted_loss={latest_val_metrics['val/weighted_loss']:.6f}"
                    f" val/lpips={latest_val_metrics['val/lpips']:.6f}"
                    f" val/psnr={latest_val_metrics['val/psnr']:.3f}"
                )
            print(train_msg)

    final_ckpt_path = checkpoint_dir / "final.pt"
    save_checkpoint(
        checkpoint_path=final_ckpt_path,
        model=model,
        optimizer=optimizer,
        step=args.max_steps,
        latest_val_metrics=latest_val_metrics,
        args=args,
        scheduler=scheduler,
    )
    save_checkpoint(
        checkpoint_path=latest_ckpt_path,
        model=model,
        optimizer=optimizer,
        step=args.max_steps,
        latest_val_metrics=latest_val_metrics,
        args=args,
        scheduler=scheduler,
    )

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()

