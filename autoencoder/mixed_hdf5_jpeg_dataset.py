from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import yaml
from torch import Tensor
from torch.utils.data import Dataset

from autoencoder.hdf5_jpeg_dataset import HDF5JPEGImagePairDataset


def _episode_durations(h5_path: Path) -> np.ndarray:
    """Per-episode duration in SECONDS, in episode order.

    Duration is ``ep_len * median(dt)`` — recorded frames times that episode's own median frame
    interval — rather than the wall-clock span ``timestamps[-1] - timestamps[0]``, so a
    dropped-frame gap is not counted as data. Taking the median per episode makes this correct
    whether the file's timestamps are absolute or restart at each episode.
    """
    with h5py.File(h5_path, "r", locking=False) as f:
        if "timestamps" not in f:
            raise ValueError(
                f"train_hours needs a 'timestamps' dataset in {h5_path}, which is missing — "
                f"episode durations cannot be known without per-frame capture times."
            )
        ep_len = f["ep_len"][:].astype(np.int64)
        ep_offset = f["ep_offset"][:].astype(np.int64)
        timestamps = f["timestamps"][:].astype(np.int64)
    # NaN for an episode too short to have an interval of its own, filled from the file's median
    # so a stray 1-frame episode cannot poison the budget.
    med = np.asarray(
        [
            float(np.median(np.diff(timestamps[o : o + l]))) if l >= 2 else np.nan
            for o, l in zip(ep_offset, ep_len)
        ],
        dtype=np.float64,
    )
    if np.isnan(med).any():
        fallback = np.nanmedian(med) if np.isfinite(med).any() else 0.0
        med = np.where(np.isnan(med), fallback, med)
    return ep_len.astype(np.float64) * med / 1e9


def _train_episodes_for_hours(name: str, h5_path: Path, n_train: int, hours: float) -> int:
    """How many of the LEADING ``n_train`` episodes it takes to reach ``hours`` of data.

    Episodes are taken in file order and the count is the smallest one whose combined duration
    reaches the target, so the realized duration is always >= ``hours`` — the last episode
    straddles the budget rather than being split. Asking for more than the file has is clamped
    with a warning, so one small file cannot break a mixture. At least one episode is kept.
    """
    if not hours > 0:
        raise ValueError(f"train_hours={hours} for {name} must be > 0.")
    cum = np.cumsum(_episode_durations(h5_path)[:n_train])
    target = float(hours) * 3600.0
    if cum[-1] < target:
        print(
            f"[data] {name}: train_hours={hours:g} exceeds the {cum[-1] / 3600:.2f} h of "
            f"training data this file has — using all {n_train} episodes.",
            flush=True,
        )
        return n_train
    n_keep = min(n_train, int(np.searchsorted(cum, target, side="left")) + 1)
    print(
        f"[data] {name}: train_hours={hours:g} ({cum[n_keep - 1] / 3600:.2f} h realized) -> "
        f"first {n_keep}/{n_train} train episodes",
        flush=True,
    )
    return n_keep


class MixedHDF5JPEGImagePairDataset(Dataset):
    """Probabilistic mixture over several ``HDF5JPEGImagePairDataset`` files.

    Each item is drawn by (1) picking one HDF5 file according to its
    configured probability, then (2) sampling a uniform-random ordered image
    pair from within that file. Per-file work (decode, JPEG cache, h5 handles,
    pickling, camera validation) is delegated to ``HDF5JPEGImagePairDataset``,
    so all of its functionality is preserved.

    Because sampling is stochastic, the integer ``idx`` passed to
    ``__getitem__`` is only an epoch counter — it does not index a specific
    pair. ``__len__`` is the notional epoch length: ``num_samples`` if given,
    else the total enumerated-pair count across all files.

    Probabilities are honored exactly (``numpy`` categorical sampling) and are
    normalized on construction, so configs may use unnormalized weights.

    Configure via a YAML file (see ``configs/autoencoder/*.yaml``) and
    :meth:`from_config`.

    Note: ``in_memory`` loads each file's requested cameras into the shared
    class-level cache of ``HDF5JPEGImagePairDataset``; memory is additive
    across files.
    """

    def __init__(
        self,
        paths: Sequence[str],
        probs: Sequence[float],
        per_file_cameras: Optional[Sequence[Optional[Sequence[str]]]] = None,
        cameras: Optional[Sequence[str]] = None,
        transform: Optional[Callable[[np.ndarray], Tensor]] = None,
        num_samples: Optional[int] = None,
        episode_ranges: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
        in_memory: bool = False,
        seed: int = 42,
    ) -> None:
        paths = [Path(p) for p in paths]
        n = len(paths)
        if n == 0:
            raise ValueError("MixedHDF5JPEGImagePairDataset requires at least one file")
        if len(probs) != n:
            raise ValueError(f"probs ({len(probs)}) must align with paths ({n})")

        prob_arr = np.asarray(probs, dtype=np.float64)
        if np.any(prob_arr < 0) or prob_arr.sum() <= 0:
            raise ValueError("probabilities must be non-negative and sum to > 0")
        self._probs = prob_arr / prob_arr.sum()

        if per_file_cameras is None:
            per_file_cameras = [cameras] * n
        if episode_ranges is None:
            episode_ranges = [None] * n

        self._subs: List[HDF5JPEGImagePairDataset] = []
        self._names: List[str] = []
        for path, cams, ep_range in zip(paths, per_file_cameras, episode_ranges):
            resolved = cams if cams is not None else cameras
            sub = HDF5JPEGImagePairDataset(
                data_dir=str(path.parent),
                name=path.stem,
                cameras=tuple(resolved) if resolved is not None else None,
                transform=transform,
                episode_range=ep_range,
                in_memory=in_memory,
            )
            self._subs.append(sub)
            self._names.append(path.stem)

        self._n = n
        self._base_seed = int(seed)
        self._rng: Optional[np.random.Generator] = None
        self._length = (
            num_samples
            if num_samples is not None
            else sum(len(s) for s in self._subs)
        )

    # ── construction from config ─────────────────────────────────────────────

    @classmethod
    def count_episodes(cls, paths: Sequence[str]) -> List[int]:
        return [
            HDF5JPEGImagePairDataset.count_episodes(
                data_dir=str(Path(p).parent), name=Path(p).stem
            )
            for p in paths
        ]

    @classmethod
    def from_config(
        cls,
        config_path: str,
        split: Optional[str] = None,
        val_on_train: bool = False,
        **overrides,
    ) -> "MixedHDF5JPEGImagePairDataset":
        """Build a mixture from a YAML config.

        ``split`` is ``"train"``, ``"val"``, or ``None`` (full range for every
        file). For a held-out split, each file's number of validation episodes
        is read from its ``val_episodes`` entry in the config (default 0); its
        trailing ``val_episodes`` episodes form the ``"val"`` split and the rest
        form ``"train"``. The global ``--val-episodes`` flag is not used. Files
        with ``val_episodes == 0`` are dropped from the ``"val"`` split (and the
        remaining probabilities renormalized inside ``__init__``).

        ``train_hours`` (top-level default and/or per file, default unset = no limit) caps the
        TRAIN split at that many hours of data per file: episodes are taken from the start of the
        file until their combined duration reaches the budget, so the realized total is always
        >= the request. ``"val"`` is unaffected, so runs at different budgets stay comparable.

        ``overrides`` forwards ``transform``, ``in_memory``, ``num_samples``,
        and ``seed`` to the constructor.
        """
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        default_cameras = cfg.get("cameras")
        entries = cfg["files"]
        paths = [Path(e["path"]) for e in entries]
        probs = [float(e["prob"]) for e in entries]
        cameras = [e.get("cameras", default_cameras) for e in entries]
        val_counts = [int(e.get("val_episodes", 0)) for e in entries]
        train_hours = [e.get("train_hours", cfg.get("train_hours")) for e in entries]

        if val_on_train or split is None:
            # No held-out split: every file contributes all of its episodes, trimmed only by
            # train_hours (train and val then read the same subset).
            if any(h is not None for h in train_hours):
                totals = cls.count_episodes(paths)
                ranges: List[Optional[Tuple[int, int]]] = [
                    None if h is None
                    else (0, _train_episodes_for_hours(p.stem, p, t, float(h)))
                    for p, t, h in zip(paths, totals, train_hours)
                ]
            else:
                ranges = [None] * len(paths)
            return cls(
                paths=paths,
                probs=probs,
                per_file_cameras=cameras,
                episode_ranges=ranges,
                **overrides,
            )

        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train', 'val', or None, got {split!r}")

        totals = cls.count_episodes(paths)

        sel_paths: List[Path] = []
        sel_probs: List[float] = []
        sel_cams: List[Optional[Sequence[str]]] = []
        sel_ranges: List[Tuple[int, int]] = []
        for path, prob, cams, total, vc, th in zip(
            paths, probs, cameras, totals, val_counts, train_hours
        ):
            if vc < 0 or vc >= total:
                raise ValueError(
                    f"val_episodes={vc} for {path.name} must be in [0, {total}) "
                    f"(file has {total} episodes)."
                )
            if split == "train":
                n_train = total - vc
                if th is not None:
                    n_train = _train_episodes_for_hours(path.stem, path, n_train, float(th))
                sel_ranges.append((0, n_train))
            else:  # "val"
                if vc == 0:
                    # This file contributes no validation episodes.
                    continue
                sel_ranges.append((total - vc, total))
            sel_paths.append(path)
            sel_probs.append(prob)
            sel_cams.append(cams)

        if split == "val" and not sel_paths:
            raise ValueError(
                "No file has val_episodes > 0; the validation split is empty. "
                "Set per-file 'val_episodes' in the mixture config."
            )

        return cls(
            paths=sel_paths,
            probs=sel_probs,
            per_file_cameras=sel_cams,
            episode_ranges=sel_ranges,
            **overrides,
        )

    # ── sampling ──────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return self._length

    def _make_rng(self) -> np.random.Generator:
        worker = torch.utils.data.get_worker_info()
        worker_id = 0 if worker is None else worker.id
        # Fold in torch's per-worker seed (rotated per epoch by the DataLoader)
        # so persistent workers reshuffle across epochs, while staying
        # reproducible from ``seed``.
        seed = (
            (self._base_seed * 1_000_003)
            ^ (worker_id * 9176)
            ^ (torch.initial_seed() & 0xFFFFFFFF)
        )
        return np.random.default_rng(seed)

    def __getitem__(self, idx: int) -> dict:
        if idx < 0:
            idx = self._length + idx
        if idx < 0 or idx >= self._length:
            raise IndexError(
                f"Index {idx} out of range for dataset length {self._length}"
            )

        if self._rng is None:
            self._rng = self._make_rng()

        sub_idx = int(self._rng.choice(self._n, p=self._probs))
        sub = self._subs[sub_idx]
        pair_idx = int(self._rng.integers(0, sub._total_pairs))
        item = sub[pair_idx]
        item["source"] = self._names[sub_idx]
        return item

    # ── pickling for DataLoader workers ──────────────────────────────────────

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # Re-seed lazily per worker; sub-datasets handle their own state.
        state["_rng"] = None
        return state
