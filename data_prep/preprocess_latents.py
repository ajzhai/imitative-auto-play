#!/usr/bin/env python3
"""Pre-encode an HDF5 teleop dataset into per-camera latents.

For each camera, load its autoencoder and encode every frame's JPEG into a latent.
Each camera's ``checkpoint`` is either

  * a **checkpoint path from ``autoencoder/train.py``** (fine-tuned DC-AE); or
  * a **HuggingFace DC-AE model id** (e.g. ``mit-han-lab/dc-ae-f32c32-mix-1.0-diffusers``),
    which uses those pretrained weights directly, with no finetuning. The same string
    is recorded in ``meta.json``, so ``ae_io.load_ae`` decodes these latents unchanged at
    visualization time. Weights come from the local HF cache (``HF_HUB_OFFLINE=1`` by
    default); run once with ``HF_HUB_OFFLINE=0`` to download a model that isn't cached.

The ``output`` config value names an output *directory* written as contiguous
``.npy`` files (memory-mappable, so the training dataset can either load them fully
into RAM or read rows lazily off disk without HDF5 chunk-read amplification):

    ``<output>/latents/<camera>.npy``  (N, C, h, w) float32, contiguous
    ``<output>/state/<name>.npy``      (N, K) float32   (all state streams)
    ``<output>/timestamps.npy``        (N,) int64
    ``<output>/meta.json``             ep_len / ep_offset / episode_ids + shapes
    ``<output>/stats.json``            normalization stats: per-camera per-channel
                                       latent mean/std + per-stream state mean/std
    ``<output>/preprocess.yaml``       a copy of the config used (provenance)

A camera whose ``latents/<camera>.npy`` already exists with the right number of
frames is skipped (no AE load, no encoding) and only its stats are (re)computed —
so re-running on an existing output directory just adds ``stats.json``. Set
``overwrite_latents: true`` in the config to force re-encoding.

Run from the repository root:
    python -m data_prep.preprocess_latents --config configs/preprocess/single_mug_play_prehensile.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from io import BytesIO
from pathlib import Path

# Allow many worker processes to open the same HDF5 source read-only over NFS
# (HDF5's default file locking errors out there). Must be set before h5py import.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

# Default to offline HF Hub: the DC-AE config is cached locally (see README setup)
# and online mode makes a slow, throttled round-trip per load to revalidate it.
# Must be set before diffusers/huggingface_hub import. Override with HF_HUB_OFFLINE=0.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Importing torch/torchvision is slow (especially over NFS), so print first —
# otherwise the script looks dead for the first several seconds.
print("[preprocess] loading libraries (torch, diffusers) ...", flush=True)

import h5py
import numpy as np
import torch
import torchvision.transforms as T
import yaml
from numpy.lib.format import open_memmap
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

# Run from the repo root; ``ae_io`` supplies the shared "is this a hub id?" test so the
# encode and decode sides agree on how an AE spec is interpreted.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from world_model import ae_io
from autoencoder.dc_ae import DCAE


class _Encoder:
    """Wraps an autoencoder for preprocessing.

    Normalizes ``[0,1]`` images the way the AE was trained, encodes, and returns a
    ``(B, C, h, w)`` latent.
    """

    def __init__(self, model, ae_type: str, info: dict) -> None:
        self.model = model
        self.ae_type = ae_type
        self.info = info  # provenance recorded in meta.json

    @classmethod
    def build(cls, checkpoint: str, device: torch.device, image_size: int) -> "_Encoder":
        """``checkpoint`` is an ``autoencoder/train.py`` checkpoint path or a HuggingFace DC-AE model id."""
        if ae_io.is_hf_model_id(checkpoint):
            print(f"[preprocess]   loading pretrained DC-AE ({checkpoint}) ...", flush=True)
            # Weights from the HF cache (HF_HUB_OFFLINE=1 above); no finetuning.
            model = DCAE(dc_ae_model=checkpoint, pretrained=True)
            info = {"type": "dc_ae", "checkpoint": checkpoint, "dc_ae_model": checkpoint,
                    "pretrained": True}
            return cls(model.eval().to(device), "dc_ae", info)
        print(f"[preprocess]   reading checkpoint {checkpoint} ...", flush=True)
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        a = ckpt["args"]
        ae_type = a["model"]
        if ae_type == "dc_ae":
            dc_ae_model = a["dc_ae_model"]
            # Config read from the local HF cache (HF_HUB_OFFLINE=1) — offline + fast.
            print(f"[preprocess]   building DC-AE ({dc_ae_model}) ...", flush=True)
            model = DCAE(dc_ae_model=dc_ae_model, pretrained=False)
            info = {"type": ae_type, "checkpoint": str(checkpoint), "dc_ae_model": dc_ae_model}
        else:
            raise NotImplementedError(
                f"Unsupported AE model {ae_type!r} in {checkpoint}. Supported: 'dc_ae'."
            )
        model.load_state_dict(ckpt["model"])
        return cls(model.eval().to(device), ae_type, info)

    @torch.no_grad()
    def encode(self, img01: torch.Tensor) -> torch.Tensor:
        """``img01`` (B,3,H,W) in ``[0,1]`` on device -> latent ``(B, C, h, w)``."""
        if self.ae_type == "dc_ae":
            x = img01 * 2.0 - 1.0  # [0,1] -> [-1,1]
            return self.model.dc_ae.encode(x).latent
        raise NotImplementedError(self.ae_type)


class _FrameDataset(Dataset):
    """Reads + decodes + transforms one camera's JPEG frames.

    Run inside DataLoader workers so the (single-threaded, CPU-bound) JPEG decode
    is parallelized and overlaps GPU encoding — otherwise the GPU starves. Each
    worker opens its own HDF5 handle lazily (h5py handles can't cross processes).
    """

    def __init__(self, h5_path: str, camera: str, transform) -> None:
        self.h5_path = str(h5_path)
        self.camera = camera
        self.transform = transform
        self._ds = None
        with h5py.File(self.h5_path, "r") as f:
            self._n = int(f[f"cameras/{camera}"].shape[0])

    def __len__(self) -> int:
        return self._n

    def _dataset(self):
        if self._ds is None:
            self._ds = h5py.File(self.h5_path, "r")[f"cameras/{self.camera}"]
        return self._ds

    def __getitem__(self, i: int):
        blob = self._dataset()[i]
        with Image.open(BytesIO(bytes(blob))) as im:
            return i, self.transform(im.convert("RGB"))

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_ds"] = None  # reopen per worker
        return state


def latent_channel_stats(npy_path: Path, block: int = 50_000) -> dict:
    """Per-channel mean/std of an ``(N, C, h, w)`` latent ``.npy``, streamed in blocks
    (float64 accumulators over the ``(N, h, w)`` axes)."""
    mm = np.load(npy_path, mmap_mode="r")
    n, c = mm.shape[0], mm.shape[1]
    count = 0
    total = np.zeros(c, dtype=np.float64)
    total_sq = np.zeros(c, dtype=np.float64)
    for i in tqdm(
        range(0, n, block),
        desc=f"  stats {npy_path.stem}",
        unit="blk",
        total=(n + block - 1) // block,
        leave=False,
    ):
        x = np.asarray(mm[i : i + block], dtype=np.float64)
        total += x.sum(axis=(0, 2, 3))
        total_sq += (x * x).sum(axis=(0, 2, 3))
        count += x.shape[0] * x.shape[2] * x.shape[3]
    mean = total / count
    var = np.maximum(total_sq / count - mean * mean, 0.0)
    return {"mean": mean.tolist(), "std": np.sqrt(var).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-encode images to DC-AE latents.")
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    source = Path(cfg["source"])
    output_dir = Path(cfg["output"])
    image_size = int(cfg.get("image_size", 224))
    batch_size = int(cfg.get("batch_size", 64))
    num_workers = int(cfg.get("num_workers", 8))
    device = torch.device(
        cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )
    cameras_cfg = cfg["cameras"]  # {cam: {checkpoint: ...}}
    overwrite_latents = bool(cfg.get("overwrite_latents", False))

    # AE provenance from a previous run, reused for cameras we skip re-encoding.
    prev_ae_info = {}
    if (output_dir / "meta.json").exists():
        with open(output_dir / "meta.json") as f:
            prev_ae_info = json.load(f).get("ae", {})

    print(
        f"[preprocess] source: {source}\n"
        f"[preprocess] output: {output_dir} | cameras: {list(cameras_cfg)} | device: {device}",
        flush=True,
    )
    print(
        "[preprocess] (the DC-AE backend (diffusers) initializes on first model build — "
        "can take a minute) ...",
        flush=True,
    )

    # DataLoader workers produce [0,1] images; each _Encoder applies its own
    # AE-specific normalization (DC-AE -> [-1,1]).
    transform = T.Compose(
        [
            T.ToTensor(),
            T.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
        ]
    )

    (output_dir / "latents").mkdir(parents=True, exist_ok=True)
    (output_dir / "state").mkdir(parents=True, exist_ok=True)
    # Keep a copy of the config next to the data so it is traceable (skipped when
    # re-running directly from that copy, e.g. to add stats to an existing dir).
    cfg_copy = output_dir / "preprocess.yaml"
    if Path(args.config).resolve() != cfg_copy.resolve():
        shutil.copy2(args.config, cfg_copy)

    print(f"[preprocess] opening source {source} ...", flush=True)
    with h5py.File(source, "r") as src:
        n_frames = int(src["timestamps"].shape[0])
        state_names = list(src["state"].keys())
        print(
            f"[preprocess] {n_frames} frames; copying {len(state_names)} state "
            f"arrays + timestamps ...",
            flush=True,
        )
        state_stats = {}
        for name in tqdm(state_names, desc="state", unit="arr"):
            arr = src[f"state/{name}"][:]
            np.save(output_dir / "state" / f"{name}.npy", arr)
            flat = np.asarray(arr, dtype=np.float64).reshape(arr.shape[0], -1)
            state_stats[name] = {
                "mean": flat.mean(axis=0).tolist(),
                "std": flat.std(axis=0).tolist(),
            }
        np.save(output_dir / "timestamps.npy", src["timestamps"][:])
        ep_len = src["ep_len"][:].astype(np.int64)
        ep_offset = src["ep_offset"][:].astype(np.int64)
        episode_ids = [
            x.decode() if isinstance(x, (bytes, bytearray)) else str(x)
            for x in src["episode_ids"][:]
        ]

        cam_attrs = {}
        cam_shapes = {}
        latent_stats = {}
        n_cams = len(cameras_cfg)
        for cam_i, (cam, cam_cfg) in enumerate(cameras_cfg.items(), start=1):
            npy_path = output_dir / "latents" / f"{cam}.npy"
            if not overwrite_latents and npy_path.exists():
                existing = np.load(npy_path, mmap_mode="r")
                if existing.shape[0] == n_frames:
                    print(
                        f"[preprocess] [{cam_i}/{n_cams}] {cam}: latents exist "
                        f"{tuple(existing.shape)} — skipping encode, computing stats only.",
                        flush=True,
                    )
                    cam_shapes[cam] = tuple(int(x) for x in existing.shape[1:])
                    cam_attrs[cam] = prev_ae_info.get(
                        cam,
                        {"type": "unknown (precomputed)", "checkpoint": str(cam_cfg["checkpoint"])},
                    )
                    del existing
                    latent_stats[cam] = latent_channel_stats(npy_path)
                    continue
                print(
                    f"[preprocess] [{cam_i}/{n_cams}] {cam}: existing latents have "
                    f"{existing.shape[0]} frames, expected {n_frames} — re-encoding.",
                    flush=True,
                )
                del existing
            print(
                f"[preprocess] [{cam_i}/{n_cams}] loading autoencoder for {cam} ...",
                flush=True,
            )
            encoder = _Encoder.build(str(cam_cfg["checkpoint"]), device, image_size)
            cam_attrs[cam] = encoder.info

            # Decode JPEGs in worker processes so the GPU stays fed.
            loader_kwargs = dict(
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
            )
            if num_workers > 0:
                loader_kwargs["prefetch_factor"] = 4
            loader = DataLoader(_FrameDataset(source, cam, transform), **loader_kwargs)

            out_mm = None  # contiguous .npy memmap, created once we know the shape
            pbar = tqdm(total=n_frames, unit="frame", desc=f"{cam} ({cam_i}/{n_cams})")
            for idx_batch, img_batch in loader:
                latent = encoder.encode(img_batch.to(device, non_blocking=True))  # (B, C, h, w)
                latent_np = latent.float().cpu().numpy()

                if out_mm is None:
                    c, h, w = latent_np.shape[1:]
                    cam_shapes[cam] = (int(c), int(h), int(w))
                    out_mm = open_memmap(
                        output_dir / "latents" / f"{cam}.npy",
                        mode="w+",
                        dtype=np.float32,
                        shape=(n_frames, c, h, w),
                    )
                # shuffle=False -> batch indices are contiguous and in order.
                start, end = int(idx_batch[0]), int(idx_batch[-1]) + 1
                out_mm[start:end] = latent_np
                pbar.update(end - start)
            out_mm.flush()
            del out_mm
            pbar.close()

            del encoder
            if device.type == "cuda":
                torch.cuda.empty_cache()
            latent_stats[cam] = latent_channel_stats(npy_path)

        # The world model stacks all views through one shared patch-embed, so every
        # camera must produce the same latent shape (all cameras must use a DC-AE of the same configuration).
        if len(set(cam_shapes.values())) != 1:
            raise ValueError(
                "All cameras must produce the same latent shape; got "
                f"{cam_shapes}. Use one AE family (matching config) across cameras."
            )
        latent_shape = next(iter(cam_shapes.values()))

    meta = {
        "cameras": list(cameras_cfg.keys()),
        "latent_shape": list(latent_shape),
        "n_frames": n_frames,
        "image_size": image_size,
        "source": str(source),
        "ep_len": ep_len.tolist(),
        "ep_offset": ep_offset.tolist(),
        "episode_ids": episode_ids,
        "ae": cam_attrs,
    }
    with open(output_dir / "meta.json", "w") as f:
        json.dump(meta, f)

    # Normalization stats consumed by the dataset / world model.
    with open(output_dir / "stats.json", "w") as f:
        json.dump({"latents": latent_stats, "state": state_stats}, f)

    print(f"[preprocess] wrote {output_dir}", flush=True)


if __name__ == "__main__":
    main()
