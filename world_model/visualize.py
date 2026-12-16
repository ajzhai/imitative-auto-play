#!/usr/bin/env python3
"""Visualize GenerativeWorldModel (GWM) open-loop rollouts against ground-truth.

The diffusion sibling of ``visualize.py``. Loads ground-truth sequences, the per-camera
DC-AEs and a trained GWM (EMA weights if present), then samples an open-loop rollout in
latent space — from ``num_hist`` context frames, autoregressively *sample* (denoise)
``prediction_horizon`` future frames — and decodes to images. Each PNG is V groups of three
rows (GT / AE-recon / sampled prediction), one column per timestep; an mp4 with a 3-row x
V-column layout is also written. The first ``num_pred`` sampled frames come from all-GT
context (teacher-forced); the rest are genuinely open-loop.

    python -m world_model.visualize --config configs/visualize/mug.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

print("[visualize] loading libraries (torch, diffusers) ...", flush=True)

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import yaml
from PIL import Image, ImageDraw
from torchvision.transforms import InterpolationMode
from torchvision.utils import make_grid

from world_model import ae_io
from world_model.latent_sequence_dataset import LatentSequenceDataset
from world_model.generative_world_model import GenerativeWorldModel
from world_model.viz_utils import PAD, compose_sequence_image, read_gt_images, report_psnr, write_mp4


def _phase(t: int, num_hist: int, num_pred: int):
    """(label, color) for timestep t: context / teacher-forced / open-loop."""
    if t < num_hist:
        return "context", (130, 130, 130)
    if t < num_hist + num_pred:
        return "teacher-forced", (40, 120, 255)
    return "open-loop", (230, 60, 60)


def compose_video_frame(gt_t, recon_t, pred_t, cameras, t, total, num_hist, num_pred,
                        margin: int = 64, header: int = 28) -> np.ndarray:
    """One video frame for timestep ``t``: a 3-row (GT / Recon / Pred) x V-column grid
    with a timestep+phase title. Inputs are ``(V, 3, Hs, Ws)`` in [0,1]."""
    stack = torch.cat([gt_t, recon_t, pred_t], dim=0)  # (3V, 3, Hs, Ws)
    grid = make_grid(stack, nrow=len(cameras), padding=PAD)
    arr = (grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    strip = Image.fromarray(arr)
    canvas = Image.new("RGB", (margin + strip.width, header + strip.height), (255, 255, 255))
    canvas.paste(strip, (margin, header))
    draw = ImageDraw.Draw(canvas)

    label, color = _phase(t, num_hist, num_pred)
    draw.text((4, 6), f"t={t}/{total - 1}  {label}", fill=color)
    hs, ws = gt_t.shape[-2], gt_t.shape[-1]
    for r, name in enumerate(("GT", "Recon", "Pred")):
        draw.text((4, header + PAD + r * (hs + PAD) + hs // 2 - 6), name, fill=(0, 0, 0))
    for c, cam in enumerate(cameras):
        draw.text((margin + PAD + c * (ws + PAD) + 2, header - 14), cam, fill=(0, 0, 0))
    return np.asarray(canvas)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize GWM predictions.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--wm-checkpoint", type=str, default=None, help="override wm_checkpoint")
    parser.add_argument("--output-dir", type=str, default=None, help="override output_dir")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.wm_checkpoint is not None:
        cfg["wm_checkpoint"] = args.wm_checkpoint
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    num_sequences = int(cfg.get("num_sequences", 8))
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[visualize] wm_checkpoint={cfg['wm_checkpoint']} | "
        f"latents_dir={cfg['latents_dir']} | device={device}",
        flush=True,
    )

    # ── world model (EMA weights if available) ────────────────────────────────
    print("[visualize] loading GWM checkpoint ...", flush=True)
    ckpt = torch.load(cfg["wm_checkpoint"], map_location="cpu", weights_only=False)
    model = GenerativeWorldModel(**ckpt["model_args"]).to(device).eval()
    if "dyn_infer_steps" in cfg:
        model.dyn_infer_steps = int(cfg["dyn_infer_steps"])
    if "noise_context_at_inference" in cfg:
        model.noise_context_at_inference = bool(cfg["noise_context_at_inference"])
    if "stabilization_level" in cfg:
        model.scheduler.stabilization_level = int(cfg["stabilization_level"])
    state = ckpt.get("ema", ckpt["model"])
    model.load_state_dict(state)
    data_cfg = ckpt["config"]["data"]
    cameras = list(data_cfg["cameras"])
    num_hist, num_pred, frameskip = (
        int(data_cfg["num_hist"]), int(data_cfg["num_pred"]), int(data_cfg["frameskip"])
    )

    # ── data + per-camera autoencoders (from preprocess provenance) ───────────
    latents_dir = Path(cfg["latents_dir"])
    pp = ae_io.read_provenance(latents_dir)
    source = pp["source"]
    image_size = int(pp.get("image_size", 224))
    print(f"[visualize] loading {len(cameras)} per-camera autoencoder(s) ...", flush=True)
    aes = {}
    for cam in cameras:
        print(f"[visualize]   loading autoencoder for {cam} ...", flush=True)
        aes[cam] = ae_io.load_ae(pp["cameras"][cam]["checkpoint"], device)

    transform = T.Compose([
        T.ToTensor(),
        T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
    ])

    horizon = int(cfg.get("prediction_horizon", num_pred))

    # ── sample clips (optionally from the held-out tail episodes) ─────────────
    episode_range = None
    if cfg.get("val_episodes"):
        with open(latents_dir / "meta.json") as f:
            total = len(json.load(f)["ep_len"])
        episode_range = (total - int(cfg["val_episodes"]), total)
    # Clips of num_hist + horizon steps (num_hist context + horizon future GT + actions).
    ds = LatentSequenceDataset(
        str(latents_dir), cameras, num_hist, horizon, frameskip,
        episode_range, in_memory=False, action_keys=data_cfg.get("action_keys"),
        proprio_keys=data_cfg.get("proprio_keys"),
    )

    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    n = min(num_sequences, len(ds))
    idxs = rng.choice(len(ds), size=n, replace=False)

    # ── assemble batch (latents from disk, GT images from the source) ─────────
    print(f"[visualize] reading {n} clips + ground-truth frames from {source} ...", flush=True)
    items = [ds[int(i)] for i in idxs]
    batch = {k: torch.stack([it[k] for it in items]).to(device) for k in ("latents", "proprio", "action")}
    with h5py.File(source, "r") as src:
        gt_images = torch.stack(
            [read_gt_images(src, cameras, ds.clip_frames(int(i)), transform) for i in idxs]
        )  # (B, T, V, 3, Hs, Ws)

    # ── sample the open-loop rollout ──────────────────────────────────────────
    print(f"[visualize] sampling {horizon}-step rollout (dyn_infer_steps={model.dyn_infer_steps}) + decoding ...", flush=True)
    ctx_lat, ctx_prop = batch["latents"][:, :num_hist], batch["proprio"][:, :num_hist]
    roll_latents, _ = model.rollout(ctx_lat, ctx_prop, batch["action"], horizon)  # (B, horizon, V, C, h, w)

    hs, ws = gt_images.shape[-2:]
    decode_chunk = int(cfg.get("decode_chunk", 64))  # frames per AE decode call

    def decode_views(latents: torch.Tensor) -> torch.Tensor:
        """(B, S, V, C, h, w) raw latents -> (B, S, V, 3, hs, ws) in [0,1]."""
        if latents.shape[1] == 0:
            return latents.new_zeros(latents.shape[0], 0, len(cameras), 3, hs, ws)
        b, s = latents.shape[:2]
        flat = latents.reshape(b * s, *latents.shape[2:])  # (B*S, V, C, h, w)
        views = []
        for v, cam in enumerate(cameras):
            # Decode in chunks of `decode_chunk` frames to bound peak GPU memory.
            parts = [ae_io.decode_latents(aes[cam], flat[i:i + decode_chunk, v])
                     for i in range(0, b * s, decode_chunk)]
            imgs = F.interpolate(
                torch.cat(parts), size=(hs, ws), mode="bilinear", align_corners=False,
            )  # (B*S, 3, hs, ws)
            views.append(imgs.reshape(b, s, 3, hs, ws))
        return torch.stack(views, dim=2)

    # AE-recon of GT = decode the stored latents over the full clip. The prediction row
    # is num_hist blanks (context, unpredicted) + the sampled rollout.
    recon_images = decode_views(batch["latents"])  # (B, T, V, 3, Hs, Ws), T = num_hist + horizon
    roll_images = decode_views(roll_latents)        # (B, horizon, V, ...)
    blank = torch.full((n, num_hist, len(cameras), 3, hs, ws), 0.5, device=device)
    pred_full = torch.cat([blank, roll_images], dim=1)  # (B, T, V, 3, Hs, Ws)

    # Vertical dividers: context | teacher-forced | open-loop.
    dividers = [(num_hist - 1, (40, 120, 255), "ctx|tf")]
    if horizon > num_pred:
        dividers.append((num_hist + num_pred - 1, (230, 60, 60), "tf|open-loop"))

    # PSNR over the sampled (rollout) frames num_hist..T-1, aligned to GT / AE-recon.
    n_steps = gt_images.shape[1]
    report_psnr(
        pred_full[:, num_hist:], gt_images[:, num_hist:].to(device),
        recon_images[:, num_hist:], list(range(num_hist, n_steps)),
    )

    # ── per sequence: a PNG montage + an mp4 video ────────────────────────────
    fps = int(cfg.get("fps", 4))
    n_steps = gt_images.shape[1]
    gt_c, recon_c, pred_c = gt_images.cpu(), recon_images.cpu(), pred_full.cpu()
    for b in range(n):
        gt_seq = gt_c[b].permute(1, 0, 2, 3, 4)       # (V, n_steps, 3, Hs, Ws)
        recon_seq = recon_c[b].permute(1, 0, 2, 3, 4)
        pred_seq = pred_c[b].permute(1, 0, 2, 3, 4)
        img = compose_sequence_image(gt_seq, recon_seq, pred_seq, cameras, ws, dividers=dividers)
        png_path = output_dir / f"seq_{b:02d}.png"
        img.save(png_path)

        frames = [
            compose_video_frame(gt_c[b, t], recon_c[b, t], pred_c[b, t], cameras, t, n_steps, num_hist, num_pred)
            for t in range(n_steps)
        ]
        mp4_path = output_dir / f"seq_{b:02d}.mp4"
        write_mp4(mp4_path, frames, fps)
        print(f"[visualize] wrote {png_path} and {mp4_path}", flush=True)

    print(f"[visualize] {n} sequence visualizations (png + mp4) in {output_dir}", flush=True)


if __name__ == "__main__":
    main()
