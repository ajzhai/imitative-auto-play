"""Recorded-JPEG frames as an observation source (shared by the image-observation BC path).

Every preprocessed latent directory records the HDF5 it was encoded from in
``meta.json["source"]``, and its rows are aligned with that file row-for-row. That makes the
source h5 a drop-in *pixel* source for anything that today reads ``latents/<cam>.npy``: same
frame indices, same episodes, same splits, same ``stats.json`` for the non-visual streams — only
the observation representation differs. This module owns the three things that has to get right:

  * ``resolve_h5``      — where the file actually is (``$WM_H5_ROOT`` staging + locality guard)
  * ``check_alignment`` — proof that h5 row ``i`` is the same frame as latent row ``i``
  * ``H5FrameReader``   — per-worker lazy handles + JPEG decode to uint8

Two hazards motivate the guards. (1) a temporal resampling tool (not part of this release) copies ``meta["source"]``
verbatim while re-striding the rows and never persists the mapping, so a resampled directory
points at an h5 whose row ``i`` is a *different* frame — training would silently pair images with
another timestep's actions. (2) A random single-frame read costs ~78 ms over this cluster's NFS
(vs 0.06 ms warm from a local copy), i.e. ~3.7 s per training step, so an NFS-resident h5 is
refused rather than turning a 15 h run into a three-week one. Stage it with
``data_prep/stage_h5.py`` and export ``$WM_H5_ROOT``.
"""

from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # before h5py: NFS has no locking

import h5py  # noqa: E402
from PIL import Image  # noqa: E402

H5_ROOT_ENV = "WM_H5_ROOT"
_NETWORK_FSTYPES = ("nfs", "cifs", "smb", "fuse.", "9p")
_STAGE_HINT = (
    "stage it locally first:\n"
    "    python -m data_prep.stage_h5 --mixture <mixture.yaml> --dest /path/to/local/wm_h5\n"
    f"    export {H5_ROOT_ENV}=/path/to/local/wm_h5"
)


def resolve_h5(source: str) -> Path:
    """``meta["source"]`` -> the h5 to actually open.

    ``$WM_H5_ROOT`` redirects by basename (the same convention ``$WM_DATA_ROOT`` uses for latent
    dirs), so a staged local copy is picked up without editing any config. A set-but-missing root
    is an error, never a silent fall back to the slow original.
    """
    root = os.environ.get(H5_ROOT_ENV)
    if not root:
        return Path(source)
    cand = Path(root) / Path(source).name
    if not cand.exists():
        raise FileNotFoundError(
            f"${H5_ROOT_ENV}={root} is set but {cand} does not exist (source {source}). "
            f"Not falling back to the original — that would be ~80x slower. {_STAGE_HINT}"
        )
    return cand


def path_fstype(path: Path) -> str:
    """Filesystem type of the mount holding ``path`` (longest matching mountpoint)."""
    target, best = str(Path(path).resolve()), ("", "")
    try:
        with open("/proc/mounts") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mnt, fstype = parts[1], parts[2]
                if (target == mnt or target.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best[0]):
                    best = (mnt, fstype)
    except OSError:
        return ""
    return best[1]


def require_local(path: Path, allow_network: bool = False) -> Path:
    """Refuse an h5 on a network mount unless explicitly allowed."""
    fstype = path_fstype(path)
    if not allow_network and fstype.startswith(_NETWORK_FSTYPES):
        raise RuntimeError(
            f"{path} is on a {fstype!r} mount. Measured random single-frame read over this NFS is "
            f"~78 ms/img -> ~3.7 s per training step at batch 128 (vs ~0.06 ms warm from a local "
            f"copy), so training would look hung rather than slow. {_STAGE_HINT}\n"
            f"Set data.require_local: false to proceed anyway."
        )
    return path


def _decode_utf8(values) -> List[str]:
    return [v.decode() if isinstance(v, (bytes, bytearray)) else str(v) for v in values]


def assert_not_resampled(meta: Dict, name: str) -> None:
    """Refuse a directory whose rows were re-strided from another one.

    a temporal resampling tool (not part of this release) copies ``meta["source"]`` verbatim but keeps no mapping from
    its new rows back to source rows, so the h5 cannot be indexed with them — images would pair
    with another timestep's actions, silently.
    """
    if "resampled_from" in meta:
        raise ValueError(
            f"{name} was produced by a temporal resampling tool (resampled_from="
            f"{meta['resampled_from']!r}) which keeps meta['source'] but re-strides the rows "
            f"WITHOUT persisting the source-row mapping — image observations cannot be aligned to "
            f"it. Use the un-resampled directory, or teach resample_latents.py to save the "
            f"keep-index."
        )


def check_alignment(data_dir: Path, h5_path: Path, cameras: Sequence[str],
                    n_probe: int = 256) -> Dict:
    """Prove that ``h5_path`` row ``i`` is the same frame as ``data_dir`` latent row ``i``.

    Raises with an actionable message on any mismatch. Returns the directory's ``meta.json``.
    The timestamp spot-check is the definitive test — episode bookkeeping can agree by accident
    after a re-stride, per-frame capture times cannot.
    """
    data_dir, h5_path = Path(data_dir), Path(h5_path)
    with open(data_dir / "meta.json") as f:
        meta = json.load(f)
    assert_not_resampled(meta, data_dir.name)
    n_frames = int(meta["n_frames"])
    ep_len = np.asarray(meta["ep_len"], dtype=np.int64)
    ep_offset = np.asarray(meta["ep_offset"], dtype=np.int64)

    with h5py.File(h5_path, "r") as h5:
        missing = [c for c in cameras if f"cameras/{c}" not in h5]
        if missing:
            raise ValueError(f"cameras {missing!r} not in {h5_path}. Have: "
                             f"{sorted(h5['cameras'].keys()) if 'cameras' in h5 else []}.")
        for cam in cameras:
            rows = int(h5[f"cameras/{cam}"].shape[0])
            if rows != n_frames:
                raise ValueError(
                    f"row-count mismatch: {h5_path.name}:cameras/{cam} has {rows:,} rows but "
                    f"{data_dir.name}/meta.json says n_frames={n_frames:,}. The h5 is not the file "
                    f"these latents were encoded from (or the dir was re-strided)."
                )
        if int(ep_len.sum()) != n_frames:
            raise ValueError(f"{data_dir.name}: sum(ep_len)={int(ep_len.sum()):,} != "
                             f"n_frames={n_frames:,}.")
        if not np.array_equal(ep_offset, np.concatenate([[0], np.cumsum(ep_len)[:-1]])):
            raise ValueError(f"{data_dir.name}: ep_offset is not the cumulative sum of ep_len.")
        for key, want in (("ep_len", ep_len), ("ep_offset", ep_offset)):
            if key in h5 and not np.array_equal(np.asarray(h5[key][:], dtype=np.int64), want):
                raise ValueError(f"{key} differs between {h5_path.name} and {data_dir.name}/meta.json.")
        if "episode_ids" in h5:
            h5_ids = _decode_utf8(h5["episode_ids"][:])
            if h5_ids != _decode_utf8(meta["episode_ids"]):
                raise ValueError(f"episode_ids differ between {h5_path.name} and "
                                 f"{data_dir.name}/meta.json.")
        # Definitive row-for-row proof: per-frame capture times must agree on random indices.
        ts_path = data_dir / "timestamps.npy"
        if ts_path.exists() and "timestamps" in h5:
            ts_dir = np.load(ts_path)
            if ts_dir.shape[0] != n_frames:
                raise ValueError(f"{ts_path} has {ts_dir.shape[0]:,} entries, expected {n_frames:,}.")
            idx = np.unique(np.random.default_rng(0).integers(0, n_frames, min(n_probe, n_frames)))
            ts_h5 = np.asarray(h5["timestamps"][:])[idx]
            if not np.array_equal(ts_dir[idx], ts_h5):
                bad = int((ts_dir[idx] != ts_h5).sum())
                raise ValueError(
                    f"timestamp mismatch on {bad}/{len(idx)} probed frames between "
                    f"{h5_path.name} and {data_dir.name}/timestamps.npy: the two are NOT "
                    f"row-aligned, so images would be paired with the wrong actions."
                )
        size = int(meta.get("image_size", 224))
        h5_size = int(h5.attrs.get("image_size", size))
        if h5_size != size:
            raise ValueError(f"image_size differs: meta.json says {size}, {h5_path.name} says {h5_size}.")
    return meta


class H5FrameReader:
    """Decoded recorded frames for a set of cameras, keyed by global frame index.

    ``read(frames) -> (n, V, 3, S, S)`` uint8 in training camera order. Handles are opened lazily
    per process so the reader survives being pickled into DataLoader workers (the pattern
    ``data_prep/preprocess_latents.py`` uses). Decoding is PIL, matching ``sim.sim_eval`` at eval time
    — JPEG IDCT implementations differ slightly between libraries and decoder parity across
    train/eval is worth more than a few percent of throughput.
    """

    def __init__(self, h5_path: Path, cameras: Sequence[str], image_size: int = 224) -> None:
        self.h5_path = Path(h5_path)
        self.cameras = tuple(cameras)
        self.image_size = int(image_size)
        self._h5: Optional[h5py.File] = None
        self._ds: Optional[list] = None

    def _datasets(self) -> list:
        if self._ds is None:
            self._h5 = h5py.File(self.h5_path, "r", rdcc_nbytes=0)  # vlen: chunk cache is useless
            self._ds = [self._h5[f"cameras/{c}"] for c in self.cameras]
        return self._ds

    def read(self, frames: Sequence[int]) -> np.ndarray:
        ds = self._datasets()
        frames = np.asarray(frames, dtype=np.int64).reshape(-1)
        s = self.image_size
        out = np.empty((len(frames), len(self.cameras), 3, s, s), dtype=np.uint8)
        for j, t in enumerate(frames):
            for v, d in enumerate(ds):
                with Image.open(BytesIO(np.asarray(d[int(t)], dtype=np.uint8).tobytes())) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if arr.shape[:2] != (s, s):
                    raise ValueError(
                        f"{self.h5_path.name}:{self.cameras[v]} frame {int(t)} decodes to "
                        f"{arr.shape[:2]}, expected ({s}, {s}). The image path does no resizing on "
                        f"purpose (it would diverge from sim.sim_eval); re-record or set image_size."
                    )
                out[j, v] = arr.transpose(2, 0, 1)
        return out

    def read_one(self, frame: int) -> np.ndarray:
        return self.read([frame])[0]

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
        self._h5, self._ds = None, None

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_h5"] = state["_ds"] = None  # reopened lazily in the worker process
        return state
