#!/usr/bin/env python3
"""Paper-figure strips for selected GWM open-loop rollouts.

Takes the same config as ``world_model/visualize.py``. ``--seq`` indices refer to the ``seq_XX``
files that script writes: the clips are re-drawn with the config's ``seed`` and
``num_sequences``, so ``--seq 3`` is the clip in ``seq_03.png``. The rollout itself is
re-sampled (seeded per sequence, so reruns are reproducible), so predictions will differ
from the ones in ``seq_03.png``.

For each selected sequence and camera, writes three unlabeled single-row PNGs at native
resolution, with thin white gaps between frames:
    seq_XX_<cam>_context.png   the num_hist GT context frames fed to the model
    seq_XX_<cam>_pred.png      num_future predicted frames, subsampled evenly from the
                               rollout and ending at its final frame
    seq_XX_<cam>_gt.png        GT frames at the same timesteps as the prediction strip

    python -m world_model.visualize_paper --config configs/visualize/stir.yaml --seq 1
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import yaml
from PIL import Image
from torchvision.transforms import InterpolationMode

from world_model import ae_io
from world_model.latent_sequence_dataset import LatentSequenceDataset
from world_model.generative_world_model import GenerativeWorldModel
from world_model.viz_utils import read_gt_images


def save_strip(frames: torch.Tensor, path: Path, gap: int) -> None:
    """frames: (N, 3, H, W) in [0,1] -> a single row PNG with ``gap`` px white spacing."""
    arrs = [(f.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy() for f in frames]
    h, w = arrs[0].shape[:2]
    canvas = Image.new("RGB", (len(arrs) * w + (len(arrs) - 1) * gap, h), (255, 255, 255))
    for i, a in enumerate(arrs):
        canvas.paste(Image.fromarray(a), (i * (w + gap), 0))
    canvas.save(path)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-figure strips for selected GWM rollouts.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--seq", required=True, type=int, nargs="+",
                        help="seq_XX indices from the world_model/visualize.py run with this config")
    parser.add_argument("--num_future", type=int, default=6, help="predicted frames to keep")
    parser.add_argument("--gap", type=int, default=4, help="white px between frames")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="default: <config output_dir>/paper")
    parser.add_argument("--wm-checkpoint", type=str, default=None, help="override wm_checkpoint")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.wm_checkpoint is not None:
        cfg["wm_checkpoint"] = args.wm_checkpoint

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(cfg.get("seed", 0))
    output_dir = Path(args.output_dir or Path(cfg["output_dir"]) / "paper")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── world model (EMA weights if available), same overrides as world_model/visualize.py ──
    print("[paper] loading GWM checkpoint ...", flush=True)
    ckpt = torch.load(cfg["wm_checkpoint"], map_location="cpu", weights_only=False)
    model = GenerativeWorldModel(**ckpt["model_args"]).to(device).eval()
    if "dyn_infer_steps" in cfg:
        model.dyn_infer_steps = int(cfg["dyn_infer_steps"])
    if "noise_context_at_inference" in cfg:
        model.noise_context_at_inference = bool(cfg["noise_context_at_inference"])
    if "stabilization_level" in cfg:
        model.scheduler.stabilization_level = int(cfg["stabilization_level"])
    model.load_state_dict(ckpt.get("ema", ckpt["model"]))
    data_cfg = ckpt["config"]["data"]
    cameras = list(data_cfg["cameras"])
    num_hist, num_pred, frameskip = (
        int(data_cfg["num_hist"]), int(data_cfg["num_pred"]), int(data_cfg["frameskip"])
    )

    latents_dir = Path(cfg["latents_dir"])
    pp = ae_io.read_provenance(latents_dir)
    image_size = int(pp.get("image_size", 224))
    aes = {cam: ae_io.load_ae(pp["cameras"][cam]["checkpoint"], device) for cam in cameras}
    transform = T.Compose([
        T.ToTensor(),
        T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
    ])

    horizon = int(cfg.get("prediction_horizon", num_pred))
    if horizon % args.num_future:
        raise ValueError(f"prediction_horizon={horizon} not divisible by num_future={args.num_future}")
    stride = horizon // args.num_future
    keep = [stride * (i + 1) - 1 for i in range(args.num_future)]  # rollout indices, last = horizon-1
    print(f"[paper] keeping future steps {[k + 1 for k in keep]} of {horizon}", flush=True)

    # ── resolve seq_XX -> dataset clip, exactly as world_model/visualize.py draws them ──
    episode_range = None
    if cfg.get("val_episodes"):
        with open(latents_dir / "meta.json") as f:
            total = len(json.load(f)["ep_len"])
        episode_range = (total - int(cfg["val_episodes"]), total)
    ds = LatentSequenceDataset(
        str(latents_dir), cameras, num_hist, horizon, frameskip,
        episode_range, in_memory=False, action_keys=data_cfg.get("action_keys"),
        proprio_keys=data_cfg.get("proprio_keys"),
    )
    n = min(int(cfg.get("num_sequences", 8)), len(ds))
    idxs = np.random.default_rng(seed).choice(len(ds), size=n, replace=False)
    for s in args.seq:
        if not 0 <= s < n:
            raise ValueError(f"--seq {s} out of range: the config draws {n} sequences")

    with h5py.File(pp["source"], "r") as src:
        for s in args.seq:
            clip = int(idxs[s])
            item = ds[clip]
            lat, prop, act = (item[k].unsqueeze(0).to(device) for k in ("latents", "proprio", "action"))
            gt = read_gt_images(src, cameras, ds.clip_frames(clip), transform)  # (T, V, 3, Hs, Ws)
            hs, ws = gt.shape[-2:]

            # Seed per sequence so each strip is reproducible regardless of which --seq are given.
            torch.manual_seed(seed + s)
            roll, _ = model.rollout(lat[:, :num_hist], prop[:, :num_hist], act, horizon)
            roll = roll[0, keep]  # (num_future, V, C, h, w)

            for v, cam in enumerate(cameras):
                pred = F.interpolate(
                    ae_io.decode_latents(aes[cam], roll[:, v]), size=(hs, ws),
                    mode="bilinear", align_corners=False,
                )
                stem = output_dir / f"seq_{s:02d}_{cam}"
                save_strip(gt[:num_hist, v], Path(f"{stem}_context.png"), args.gap)
                save_strip(pred, Path(f"{stem}_pred.png"), args.gap)
                save_strip(gt[[num_hist + k for k in keep], v], Path(f"{stem}_gt.png"), args.gap)
            print(f"[paper] seq_{s:02d} (clip {clip}) -> {output_dir}/seq_{s:02d}_*.png", flush=True)


if __name__ == "__main__":
    main()
