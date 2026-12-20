#!/usr/bin/env python3
"""Shared HDF5 episode writer + JPEG encoder for scripts that synthesize datasets in sim.

Both ``sim.collect_auto_play`` (world-model TRAINING data) and ``sim.make_eval_set`` (world-model
EVALUATION data) drive the BC policy in MuJoCo and write the result in the exact on-disk schema
``mcap_to_hdf5.py`` produces, so ``data_prep/preprocess_latents.py`` and
``data_prep/prepare_image_dataset.py`` consume their output unchanged.

This module exists so the writer can be imported without dragging in the world model: importing it
from ``sim.collect_auto_play`` would pull ``ae_io``, ``planning.loaders`` and ``planning.planner`` into a
process that needs none of them.
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
from PIL import Image

# The 4 state streams the WM training config selects (proprio_keys default + command_state actions);
# both arms are 7-D: [6 arm joints, 1 gripper], grippers in [0,1]. Sim 14-D layout is
# [Larm6, Lgrip, Rarm6, Rgrip], so left = [0:7], right = [7:14] for BOTH proprio and command.
PROPRIO_KEYS = ("left_arm_proprio", "right_arm_proprio")
ACTION_KEYS = ("left_command_state", "right_command_state")


def encode_jpeg(frame: np.ndarray, image_size: int, quality: int) -> np.ndarray:
    """sRGB (H,W,3) uint8 -> resize-to-square + JPEG bytes as a uint8 array (matches
    ``mcap_to_hdf5._encode_jpeg`` and the ``sim_eval.encode_obs`` training pipeline)."""
    img = Image.fromarray(frame)
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    return np.frombuffer(buf.getvalue(), dtype=np.uint8)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


# ── HDF5 writer (minimal form of data_prep/mcap_to_hdf5.py:_TaskWriter) ──────────────
# _TaskWriter itself is not imported (its module pulls in mcap_protobuf) —
# so this replicates the exact on-disk schema its consumers (preprocess_latents, the AE-pair dataset)
# rely on: a flat per-frame axis N=sum(ep_len), contiguous per episode.
class H5EpisodeWriter:
    JPEG_DTYPE = h5py.vlen_dtype(np.uint8)
    STR_DTYPE = h5py.string_dtype(encoding="utf-8")

    def __init__(self, path: Path, cameras: List[str], image_size: int, jpeg_quality: int) -> None:
        self.cameras = list(cameras)
        self.image_size = int(image_size)
        self.jpeg_quality = int(jpeg_quality)
        self.f = h5py.File(path, "w")
        for name in ("ep_len", "ep_offset"):
            self.f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.int64)
        for name in ("episode_ids", "instructions"):
            self.f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=self.STR_DTYPE)
        self.f.create_dataset("timestamps", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(256,))
        cam_group = self.f.create_group("cameras")
        for cam in self.cameras:
            cam_group.create_dataset(cam, shape=(0,), maxshape=(None,), dtype=self.JPEG_DTYPE, chunks=(256,))
        self.f.create_group("state")
        self._state_dims: Dict[str, int] = {}
        self.n_frames = 0

    def _ensure_state(self, name: str, dim: int) -> None:
        if name in self._state_dims:
            return
        self.f["state"].create_dataset(name, shape=(0, dim), maxshape=(None, dim),
                                       dtype=np.float32, chunks=(256, dim))
        self._state_dims[name] = dim

    def write_episode(self, episode_id: str, instruction: str, timestamps: np.ndarray,
                      jpeg_blobs: Dict[str, List[np.ndarray]], state: Dict[str, np.ndarray]) -> None:
        T = int(timestamps.shape[0])
        if T <= 0:
            raise ValueError("episode has zero frames")
        offset, new_n = self.n_frames, self.n_frames + T
        self.f["timestamps"].resize((new_n,))
        self.f["timestamps"][offset:new_n] = timestamps
        for cam in self.cameras:
            ds = self.f[f"cameras/{cam}"]
            ds.resize((new_n,))
            arr = np.empty(T, dtype=object)
            arr[:] = jpeg_blobs[cam]
            ds[offset:new_n] = arr
        for name, arr in state.items():
            self._ensure_state(name, arr.shape[1])
            ds = self.f[f"state/{name}"]
            ds.resize((new_n, arr.shape[1]))
            ds[offset:new_n] = arr
        ep = self.f["ep_len"].shape[0]
        for name in ("ep_len", "ep_offset", "episode_ids", "instructions"):
            self.f[name].resize((ep + 1,))
        self.f["ep_len"][ep] = T
        self.f["ep_offset"][ep] = offset
        self.f["episode_ids"][ep] = episode_id
        self.f["instructions"][ep] = instruction or ""
        self.n_frames = new_n

    def finalize(self, attrs: Dict[str, object]) -> None:
        for k, v in attrs.items():
            self.f.attrs[k] = v
        self.f.close()
