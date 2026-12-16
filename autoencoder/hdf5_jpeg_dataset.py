from __future__ import annotations

from bisect import bisect_right
from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from tqdm.auto import tqdm


class HDF5JPEGImagePairDataset(Dataset):
    """Image-pair dataset over an HDF5 file produced by ``data_prep/mcap_to_hdf5.py``.

    File layout (per task):
        ``<data_dir>/<name>.h5``

    Datasets:
        ``ep_len``       [E]       int64
        ``ep_offset``    [E]       int64        cumulative-sum of ``ep_len``
        ``episode_ids``  [E]       vlen utf-8
        ``instructions`` [E]       vlen utf-8
        ``timestamps``   [N_total] int64
        ``cameras/<name>`` [N_total] vlen uint8   one JPEG blob per frame
        ``state/<name>``   [N_total, K] float32

    Each ``__getitem__`` yields an ordered (t1 < t2) pair from a single
    (episode, camera). When multiple cameras are requested, the dataset
    multiplies pairs across them (matching ``JPGImagePairDataset`` semantics).

    The ``in_memory`` flag loads encoded JPEG bytes for **only the requested
    cameras** into a shared class-level cache. Decoding still happens per
    sample — decoding the entire dataset to RGB would blow well past available
    RAM. Pick ``cameras`` such that ``len(cameras) × (~16 GB / camera)`` fits
    in free RAM.
    """

    # Shared so the train + val splits don't each load their own copy.
    _JPEG_BYTES_CACHE: Dict[Tuple[Path, str], np.ndarray] = {}

    @classmethod
    def _h5_path(cls, data_dir: Path, name: str) -> Path:
        return Path(data_dir) / f"{name}.h5"

    @classmethod
    def count_episodes(cls, data_dir: str, name: str) -> int:
        with h5py.File(cls._h5_path(Path(data_dir), name), "r", locking=False) as f:
            return int(f["ep_len"].shape[0])

    def __init__(
        self,
        data_dir: str,
        name: str,
        cameras: Optional[Sequence[str]] = None,
        transform: Optional[Callable[[np.ndarray], Tensor]] = None,
        num_samples: Optional[int] = None,
        episode_range: Optional[Tuple[int, int]] = None,
        in_memory: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.name = name
        self.transform = transform
        self.in_memory = in_memory

        self._h5_file_path = self._h5_path(self.data_dir, self.name)
        if not self._h5_file_path.exists():
            raise FileNotFoundError(f"Missing HDF5 file: {self._h5_file_path}")

        with h5py.File(self._h5_file_path, "r", locking=False) as f:
            ep_lens = f["ep_len"][:].astype(np.int64)
            ep_offsets = f["ep_offset"][:].astype(np.int64)
            file_cameras = [
                c.decode() if isinstance(c, (bytes, bytearray)) else str(c)
                for c in f.attrs["cameras"]
            ]
            cam_group = f["cameras"]
            available_in_file = set(cam_group.keys())

        if cameras is None:
            requested = tuple(file_cameras)
        else:
            requested = tuple(cameras)
        missing = [c for c in requested if c not in available_in_file]
        if missing:
            raise ValueError(
                f"Cameras {missing!r} not present in {self._h5_file_path}. "
                f"Available: {sorted(available_in_file)}."
            )
        self.cameras: Tuple[str, ...] = requested

        # Lazy per-worker h5 handle (only used when not in_memory).
        self._h5_handle: Optional[h5py.File] = None

        # Optional fully-resident encoded JPEG byte arrays, keyed by camera.
        self._memory_jpeg: Optional[Dict[str, np.ndarray]] = None
        if self.in_memory:
            self._memory_jpeg = {
                cam: self._load_camera_to_memory(self._h5_file_path, cam)
                for cam in self.cameras
            }

        self._buckets: List[Tuple[int, str, int]] = []
        # (global_episode_idx, num_steps, offset)
        self._episodes: List[Tuple[int, int, int]] = []
        self._prefix: List[int] = []

        total_pairs = 0
        for episode_idx, (seq_len, offset) in enumerate(zip(ep_lens, ep_offsets)):
            if episode_range is not None:
                start, end = episode_range
                if episode_idx < start or episode_idx >= end:
                    continue
            num_steps = int(seq_len)
            if num_steps < 2:
                continue

            stored_episode_idx = len(self._episodes)
            self._episodes.append((episode_idx, num_steps, int(offset)))

            pair_count = num_steps * (num_steps - 1) // 2
            for cam in self.cameras:
                total_pairs += pair_count
                self._buckets.append((stored_episode_idx, cam, num_steps))
                self._prefix.append(total_pairs)

        if total_pairs == 0:
            raise ValueError(
                "No valid image pairs found. Check data_dir/episode_range/cameras."
            )

        self._total_pairs = total_pairs
        self._length = num_samples if num_samples is not None else total_pairs

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Dict[str, object]:
        if idx < 0:
            idx = self._length + idx
        if idx < 0 or idx >= self._length:
            raise IndexError(f"Index {idx} out of range for dataset length {self._length}")

        pair_idx = idx % self._total_pairs
        bucket_idx = bisect_right(self._prefix, pair_idx)
        bucket_start = 0 if bucket_idx == 0 else self._prefix[bucket_idx - 1]
        local_pair_idx = pair_idx - bucket_start

        stored_episode_idx, camera_key, num_steps = self._buckets[bucket_idx]
        t1, t2 = self._pair_index_to_timesteps(local_pair_idx, num_steps)

        blob1, blob2 = self._get_pair_blobs(stored_episode_idx, camera_key, t1, t2)
        img1 = self._decode(blob1)
        img2 = self._decode(blob2)

        if self.transform is None:
            img1_t = self._to_tensor(img1)
            img2_t = self._to_tensor(img2)
        else:
            img1_t = self.transform(img1)
            img2_t = self.transform(img2)

        global_episode_idx = self._episodes[stored_episode_idx][0]

        return {
            "image1": img1_t,
            "image2": img2_t,
            "camera": camera_key,
            "episode_idx": global_episode_idx,
            "timestep1": t1,
            "timestep2": t2,
        }

    # ── frame retrieval ─────────────────────────────────────────────────────

    def _open_h5(self) -> h5py.File:
        if self._h5_handle is None:
            self._h5_handle = h5py.File(
                self._h5_file_path,
                "r",
                swmr=True,
                locking=False,
                rdcc_nbytes=256 * 1024 * 1024,
            )
        return self._h5_handle

    def _get_pair_blobs(
        self,
        stored_episode_idx: int,
        camera_key: str,
        t1: int,
        t2: int,
    ) -> Tuple[bytes, bytes]:
        _, _, offset = self._episodes[stored_episode_idx]

        if self._memory_jpeg is not None:
            arr = self._memory_jpeg[camera_key]
            return bytes(arr[offset + t1]), bytes(arr[offset + t2])

        ds = self._open_h5()[f"cameras/{camera_key}"]
        return bytes(ds[offset + t1]), bytes(ds[offset + t2])

    @staticmethod
    def _decode(blob: bytes) -> np.ndarray:
        with Image.open(BytesIO(blob)) as img:
            return np.array(img.convert("RGB"))

    # ── in-memory cache ─────────────────────────────────────────────────────

    # Chunked-read size for the bulk in-memory load. The on-disk camera vlen
    # datasets use chunks=(1,) to keep random-access reads cheap; pulling the
    # whole thing through one `ds[:]` call ends up walking millions of chunk
    # B-tree entries with no progress indicator. A larger Python-side stride
    # lets us emit a tqdm bar.
    _LOAD_STRIDE: int = 4096

    @classmethod
    def _load_camera_to_memory(cls, h5_path: Path, camera: str) -> np.ndarray:
        key = (h5_path, camera)
        cached = cls._JPEG_BYTES_CACHE.get(key)
        if cached is not None:
            return cached

        with h5py.File(h5_path, "r", locking=False) as f:
            ds = f[f"cameras/{camera}"]
            n = int(ds.shape[0])
            print(
                f"[HDF5JPEGImagePairDataset] loading {h5_path.name}::cameras/{camera} "
                f"into memory: {n} frames",
                flush=True,
            )
            arr = np.empty(n, dtype=object)
            stride = cls._LOAD_STRIDE
            for i in tqdm(
                range(0, n, stride),
                desc=f"  {camera}",
                unit="chunk",
                total=(n + stride - 1) // stride,
            ):
                arr[i : i + stride] = ds[i : i + stride]

        cls._JPEG_BYTES_CACHE[key] = arr
        return arr

    # ── pickling for DataLoader workers ─────────────────────────────────────

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # h5py handles cannot cross process boundaries; reopen lazily.
        state["_h5_handle"] = None
        # Keep `_memory_jpeg` so fork-based workers share the resident array via COW.
        return state

    # ── helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _pair_index_to_timesteps(pair_idx: int, num_steps: int) -> Tuple[int, int]:
        remaining = pair_idx
        for i in range(num_steps - 1):
            count = num_steps - i - 1
            if remaining < count:
                return i, i + 1 + remaining
            remaining -= count
        raise IndexError(f"pair_idx {pair_idx} out of range for num_steps={num_steps}")

    @staticmethod
    def _to_tensor(image: np.ndarray) -> Tensor:
        if image.ndim != 3:
            raise ValueError(f"Expected 3D image, got shape {image.shape}")
        if image.shape[-1] in (1, 3):
            image_hwc = image
        elif image.shape[0] in (1, 3):
            image_hwc = np.transpose(image, (1, 2, 0))
        else:
            raise ValueError(f"Unsupported image shape {image.shape}")
        if image_hwc.dtype == np.uint8:
            image_hwc = image_hwc.astype(np.float32) / 255.0
        else:
            image_hwc = image_hwc.astype(np.float32)
        return torch.from_numpy(np.transpose(image_hwc, (2, 0, 1)))
