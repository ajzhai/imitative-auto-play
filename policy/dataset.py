"""Goal-conditioned dataset over pre-encoded DC-AE latents (self-contained in ``bc/``).

Reads the SAME preprocessed directory format the world model trains on
(``data_prep/preprocess_latents.py`` output) but yields goal-conditioned policy items:

    cur_latents  (V, C, h, w)   goal_latents (V, C, h, w)
    cur_proprio  (Dp,)          goal_proprio (Dp,)
    actions      (T_a, Da)      raw, unnormalized — the model standardizes.

For each item we sample a current frame ``t`` (such that the length-``T_a`` action chunk
``a[t : t + T_a*frameskip : frameskip]`` fits inside one episode, and — with ``max_dt_ratio``
set — spans no dropped-frame gap) and a goal frame
``g = min(t + k, ep_end - 1)`` with ``k`` in ``[min_k, max_k]`` (hindsight relabeling).

The model normalizes latents/proprio/actions internally, so items are raw. Latent arrays
are memory-mapped (``in_memory=False``, default) and cached at class level; proprio/action
streams are small and always resident.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

from world_model.latent_sequence_dataset import (
    _expand_episode_spec, _gap_free_starts, _load_timestamps,
    _train_budgets, _train_episode_selection, _train_fraction_modes,
    _train_fraction_seeds, merge_exclusions)

# State streams forming the proprio / action vectors (order matters). These are the
# defaults; both are configurable per dataset (``action_keys`` / ``proprio_keys``), since
# stream names differ between datasets — e.g. ("left_arm_state", "left_ee_state",
# "right_arm_state", "right_ee_state") for proprio and the matching ``*_action`` streams.
PROPRIO_KEYS = ("left_arm_proprio", "right_arm_proprio")
ACTION_KEYS = ("left_arm_leader", "right_arm_leader", "left_eef_leader", "right_eef_leader")


def _resolve_data_root(paths: Sequence) -> List[Path]:
    """Redirect dataset directories to ``$WM_DATA_ROOT`` when set (matching by basename),
    so configs storing absolute paths run on a machine where the data lives elsewhere.
    With the env var unset, paths are used verbatim."""
    root = os.environ.get("WM_DATA_ROOT")
    return [Path(root) / Path(p).name if root else Path(p) for p in paths]


def _worker_rng(base_seed: int) -> np.random.Generator:
    """Per-worker RNG: mixes the base seed with the DataLoader worker id and torch's
    per-worker initial seed so each rank+worker draws a decorrelated stream."""
    worker = torch.utils.data.get_worker_info()
    worker_id = 0 if worker is None else worker.id
    seed = (base_seed * 1_000_003) ^ (worker_id * 9176) ^ (torch.initial_seed() & 0xFFFFFFFF)
    return np.random.default_rng(seed)


class GoalConditionedLatentDataset(Dataset):
    """Goal-conditioned items from one preprocessed dataset directory.

    Stochastic per item: ``__getitem__`` ignores the index content (uses it only for
    bounds) and draws a uniform valid ``t`` and a uniform ``k`` from its per-worker RNG,
    mirroring how the world model's ``MixedLatentSequenceDataset`` samples clips.
    """

    # Observation source seams. Everything else in this class — episode bookkeeping, the
    # valid-start scan, ``max_dt_ratio``, the (t, k) sampling, the proprio/action streams and
    # ``action_delta_stats`` — is independent of where the pixels come from, so a subclass swaps
    # the observation representation by overriding ``_OBS_KEY_*``, ``_open_observations``,
    # ``_read_frame`` and ``_obs_to_tensor`` (see ``policy/image_dataset.py``).
    _OBS_KEY_CUR = "cur_latents"
    _OBS_KEY_GOAL = "goal_latents"

    _LATENT_CACHE: dict = {}
    _STREAM_CACHE: dict = {}
    _LOAD_BLOCK = 50_000

    @classmethod
    def _load_latents(cls, root: Path, camera: str, in_memory: bool):
        key = (root, camera, in_memory)
        cached = cls._LATENT_CACHE.get(key)
        if cached is not None:
            return cached
        mm = np.load(root / "latents" / f"{camera}.npy", mmap_mode="r")
        if not in_memory:
            arr = mm  # memmap — lazy per-row reads, OS-page-cached
        else:
            arr = np.empty(mm.shape, dtype=np.float32)
            for i in tqdm(range(0, mm.shape[0], cls._LOAD_BLOCK),
                          desc=f"  load {root.name}:{camera}", unit="blk", leave=False):
                arr[i : i + cls._LOAD_BLOCK] = mm[i : i + cls._LOAD_BLOCK]
            del mm
        cls._LATENT_CACHE[key] = arr
        return arr

    @classmethod
    def _load_stream(cls, root: Path, keys: Sequence[str], name: str) -> np.ndarray:
        cache_key = (root, name, tuple(keys))
        cached = cls._STREAM_CACHE.get(cache_key)
        if cached is not None:
            return cached
        missing = [k for k in keys if not (root / "state" / f"{k}.npy").exists()]
        if missing:
            available = sorted(p.stem for p in (root / "state").glob("*.npy"))
            raise ValueError(
                f"{name}_keys {missing!r} not in {root}/state (stream names differ between "
                f"datasets — set data.{name}_keys in the train config). Available: {available}."
            )
        arr = np.concatenate(
            [np.load(root / "state" / f"{k}.npy").astype(np.float32) for k in keys], axis=1
        )
        cls._STREAM_CACHE[cache_key] = arr
        return arr

    def __init__(
        self,
        path: str,
        cameras: Sequence[str],
        action_horizon: int,
        min_k: int,
        max_k: int,
        frameskip: int = 1,
        action_keys: Optional[Sequence[str]] = None,
        proprio_keys: Optional[Sequence[str]] = None,
        in_memory: bool = False,
        episode_range: Optional[Tuple[int, int]] = None,
        exclude_episodes: Optional[Sequence] = None,
        max_dt_ratio: Optional[float] = None,
        load_goal: bool = True,
        proprio_history: int = 1,
        proprio_history_stride: int = 1,
        seed: int = 42,
    ) -> None:
        if not (1 <= min_k <= max_k):
            raise ValueError(f"require 1 <= min_k <= max_k, got min_k={min_k}, max_k={max_k}")
        self.path = Path(path)
        self.cameras: Tuple[str, ...] = tuple(cameras)
        self.action_horizon = int(action_horizon)
        self.min_k, self.max_k = int(min_k), int(max_k)
        self.frameskip = int(frameskip)
        self.action_keys: Tuple[str, ...] = tuple(action_keys) if action_keys else ACTION_KEYS
        self.proprio_keys: Tuple[str, ...] = tuple(proprio_keys) if proprio_keys else PROPRIO_KEYS
        # Recording drops frames, so consecutive rows are not always one frame interval
        # apart. An action chunk spanning a gap covers several times the normal timestep
        # while looking like a normal one, which teaches the policy that the same action
        # produces wildly different motion. When set, chunks containing an interval above
        # ``max_dt_ratio`` x the episode median are dropped (same knob as the WM dataset).
        self.max_dt_ratio = max_dt_ratio
        # ``load_goal=False`` serves items for an unconditional policy (``model.use_goal: false``):
        # no goal observation is read at all, which in image mode halves the JPEG decodes per item.
        # The goal frame is still *sampled* (see __getitem__) so the stream of current frames stays
        # identical to a goal-conditioned run on the same seed.
        self.load_goal = bool(load_goal)
        # ``proprio_history`` frames of proprio ending at t, spaced ``proprio_history_stride``
        # apart and clamped at the episode start (so an item near the start repeats its oldest
        # available frame rather than reading across the episode boundary). Only proprio is
        # stacked — observations and actions are unaffected.
        self.proprio_history = int(proprio_history)
        self.proprio_history_stride = int(proprio_history_stride)
        if self.proprio_history < 1 or self.proprio_history_stride < 1:
            raise ValueError(f"proprio_history / proprio_history_stride must be >= 1, got "
                             f"{proprio_history} / {proprio_history_stride}.")
        self._base_seed = int(seed)
        self._rng: Optional[np.random.Generator] = None

        with open(self.path / "meta.json") as f:
            meta = json.load(f)
        ep_len = np.asarray(meta["ep_len"], dtype=np.int64)
        ep_offset = np.asarray(meta["ep_offset"], dtype=np.int64)
        available = set(meta["cameras"])
        missing = [c for c in self.cameras if c not in available]
        if missing:
            raise ValueError(f"Cameras {missing!r} not in {self.path}. Available: {sorted(available)}.")
        self._proprio = self._load_stream(self.path, self.proprio_keys, "proprio")
        self._action = self._load_stream(self.path, self.action_keys, "action")
        self._open_observations(meta, in_memory)

        self.num_views = len(self.cameras)
        self.proprio_dim = self._proprio.shape[1]
        self.action_dim = self._action.shape[1]
        self.norm_stats = self._load_norm_stats()

        # Per-file exclusions (same semantics as the WM dataset): absolute episode indices,
        # dropped regardless of episode_range.
        self.excluded_episodes = _expand_episode_spec(exclude_episodes)
        oob = sorted(e for e in self.excluded_episodes if e < 0 or e >= len(ep_len))
        if oob:
            raise ValueError(
                f"exclude_episodes {oob} out of range [0, {len(ep_len)}) for {self.path.name}."
            )

        # Valid current frames per episode [off, off+L): the action chunk touches frames
        # t, t+fs, ..., t+(T_a-1)*fs, so the last frame must satisfy
        # t + (T_a-1)*fs <= off+L-1  ->  t <= off+L-1 - (T_a-1)*fs.
        span = (self.action_horizon - 1) * self.frameskip
        raw_span = span + 1  # frames the chunk touches: t .. t+(T_a-1)*fs, inclusive
        timestamps = _load_timestamps(self.path) if self.max_dt_ratio else None
        starts: List[int] = []
        ends: List[int] = []
        begins: List[int] = []   # episode start per valid start (clamps the proprio history)
        n_gap_dropped = 0
        for ep_idx, (length, offset) in enumerate(zip(ep_len, ep_offset)):
            if ep_idx in self.excluded_episodes:
                continue
            if episode_range is not None:
                lo, hi = episode_range
                if ep_idx < lo or ep_idx >= hi:
                    continue
            off, end = int(offset), int(offset) + int(length)  # [off, end)
            last_start = end - 1 - span
            if last_start < off:
                continue
            if timestamps is not None:
                # Only the action chunk is gap-checked; the hindsight goal is any later
                # frame, so a gap before it just makes it further away in wall-clock —
                # which the random k already varies.
                keep = _gap_free_starts(timestamps[off:end], raw_span, self.max_dt_ratio)
                n_gap_dropped += (last_start + 1 - off) - int(keep.sum())
                kept = [off + int(i) for i in np.flatnonzero(keep)]
                starts.extend(kept)
                ends.extend([end] * len(kept))
                begins.extend([off] * len(kept))
            else:
                starts.extend(range(off, last_start + 1))
                ends.extend([end] * (last_start + 1 - off))
                begins.extend([off] * (last_start + 1 - off))
        if timestamps is not None:
            print(f"[bc] {self.path.name}: dropped {n_gap_dropped:,} chunk start(s) spanning "
                  f"a dt gap > {self.max_dt_ratio:g}x the episode median", flush=True)
        if not starts:
            raise ValueError(
                f"No valid items in {self.path} for action_horizon={action_horizon}, "
                f"frameskip={frameskip}, episode_range={episode_range}, "
                f"exclude_episodes={sorted(self.excluded_episodes)}, "
                f"max_dt_ratio={self.max_dt_ratio}."
            )
        self._starts = np.asarray(starts, dtype=np.int64)
        self._ends = np.asarray(ends, dtype=np.int64)  # exclusive episode end per start
        self._begins = np.asarray(begins, dtype=np.int64)  # inclusive episode start per start

    _DELTA_BLOCK = 100_000  # starts per accumulation block (bounds the temporaries)

    def action_delta_stats(self) -> Dict[str, list]:
        """Per-dim mean/std of the chunk-anchored action offset ``a[t + i*fs] - p[t]``.

        This is the scale of the delta-parameterized action chunk (``model.action_relative``):
        offsets from the chunk's start pose are a small fraction of the absolute joint spread, so
        they need their own standardization or the diffusion noise swamps them. Measured here
        rather than in preprocess so existing datasets work without re-encoding — proprio/action
        streams are small and always resident.

        Exact over this dataset's own valid starts (so the train split's stats, and with
        ``train_fraction`` only the episodes actually trained on) and over all ``T_a`` chunk
        steps, accumulated in float64.
        """
        fs, n_dim = self.frameskip, self.action_dim
        s1 = np.zeros(n_dim, dtype=np.float64)
        s2 = np.zeros(n_dim, dtype=np.float64)
        n = 0
        for b0 in range(0, self._starts.shape[0], self._DELTA_BLOCK):
            st = self._starts[b0 : b0 + self._DELTA_BLOCK]
            anchor = self._proprio[st].astype(np.float64)          # p[t], the chunk anchor
            for i in range(self.action_horizon):
                d = self._action[st + i * fs].astype(np.float64) - anchor
                s1 += d.sum(axis=0)
                s2 += np.square(d).sum(axis=0)
                n += d.shape[0]
        mean = s1 / n
        var = np.maximum(s2 / n - mean**2, 0.0)
        return {"action_delta_mean": mean.tolist(), "action_delta_std": np.sqrt(var).tolist()}

    # ── observation source (overridden by policy/image_dataset.py) ──────────────
    def _open_observations(self, meta: dict, in_memory: bool) -> None:
        """Open this directory's observations and set the shapes they imply.

        ``latent_shape`` is the per-view observation shape the policy is built for (its
        ``patch_embed`` / ``pos_embed`` are sized from it); ``obs_shape`` is what ``__getitem__``
        actually yields per view, which for stored latents is the same thing."""
        self.latent_shape: Optional[Tuple[int, int, int]] = tuple(int(x) for x in meta["latent_shape"])
        self.obs_shape: Tuple[int, int, int] = self.latent_shape
        self._latents = [self._load_latents(self.path, c, in_memory) for c in self.cameras]

    def _read_frame(self, t: int) -> np.ndarray:
        """One frame's observation across views -> ``(V, C, h, w)``."""
        return np.stack([lat[t] for lat in self._latents], axis=0)

    def _obs_to_tensor(self, arr: np.ndarray) -> Tensor:
        """Observation array -> the tensor ``__getitem__`` returns (float32 for latents)."""
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    def _history_frames(self, t: int, begin: int):
        """Frame indices of the proprio history ending at ``t``, oldest first.

        ``H == 1`` returns the scalar ``t`` (so the item keeps its ``(Dp,)`` shape and a
        history-free run is byte-identical to before). Otherwise the ``H`` indices
        ``t - (H-1)*stride, ..., t`` clamped at the episode start.
        """
        if self.proprio_history == 1:
            return t
        offs = np.arange(self.proprio_history - 1, -1, -1, dtype=np.int64) * self.proprio_history_stride
        return np.maximum(t - offs, begin)

    def _load_norm_stats(self) -> Optional[Dict[str, list]]:
        """Stats from ``stats.json``, arranged to match item layouts; ``None`` if absent.
        ``latent_*`` are ``(V, C)`` nested lists ordered like ``self.cameras``; proprio /
        action stats are flat per-dim lists in stream-key order (no frameskip tiling —
        each chunk element is a single raw action)."""
        stats_path = self.path / "stats.json"
        if not stats_path.exists():
            return None
        with open(stats_path) as f:
            stats = json.load(f)
        cat = lambda keys, field: [v for k in keys for v in stats["state"][k][field]]
        return {
            "latent_mean": [stats["latents"][c]["mean"] for c in self.cameras],
            "latent_std": [stats["latents"][c]["std"] for c in self.cameras],
            "proprio_mean": cat(self.proprio_keys, "mean"),
            "proprio_std": cat(self.proprio_keys, "std"),
            "action_mean": cat(self.action_keys, "mean"),
            "action_std": cat(self.action_keys, "std"),
        }

    def __len__(self) -> int:
        return self._starts.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        if self._rng is None:
            self._rng = _worker_rng(self._base_seed)
        i = int(self._rng.integers(0, self._starts.shape[0]))
        t, end, begin = int(self._starts[i]), int(self._ends[i]), int(self._begins[i])
        # Drawn even when the goal is unused, so that an unconditional run visits exactly the
        # same (episode, t) sequence as the goal-conditioned one for a given seed.
        k = int(self._rng.integers(self.min_k, self.max_k + 1))
        g = min(t + k, end - 1)
        chunk = t + np.arange(self.action_horizon, dtype=np.int64) * self.frameskip

        f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        item = {
            self._OBS_KEY_CUR: self._obs_to_tensor(self._read_frame(t)),
            "cur_proprio": f32(self._proprio[self._history_frames(t, begin)]),
            "actions": f32(self._action[chunk]),  # (T_a, Da)
            "goal_dt": g - t,  # realized goal offset in frames (clamped near episode ends)
        }
        if self.load_goal:
            item[self._OBS_KEY_GOAL] = self._obs_to_tensor(self._read_frame(g))
            item["goal_proprio"] = f32(self._proprio[g])
        return item

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_rng"] = None  # forked workers re-seed independently
        return state


class MixedGoalConditionedDataset(Dataset):
    """Probabilistic mixture over several ``GoalConditionedLatentDataset`` directories.

    Each item picks a sub-dataset by its (normalized) probability; that sub then draws its
    own ``(t, k)``. Mirrors the world model's ``MixedLatentSequenceDataset``.
    """

    def __init__(
        self,
        paths: Sequence[str],
        probs: Sequence[float],
        cameras: Sequence[str],
        action_horizon: int,
        min_k: int,
        max_k: int,
        frameskip: int = 1,
        per_file_cameras: Optional[Sequence[Optional[Sequence[str]]]] = None,
        episode_ranges: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
        per_file_exclude: Optional[Sequence[Optional[Sequence]]] = None,
        num_samples: Optional[int] = None,
        action_keys: Optional[Sequence[str]] = None,
        proprio_keys: Optional[Sequence[str]] = None,
        in_memory: bool = False,
        max_dt_ratio: Optional[float] = None,
        load_goal: bool = True,
        proprio_history: int = 1,
        proprio_history_stride: int = 1,
        sub_cls: type = GoalConditionedLatentDataset,
        sub_kwargs: Optional[dict] = None,
        seed: int = 42,
    ) -> None:
        paths = [Path(p) for p in paths]
        n = len(paths)
        if n == 0:
            raise ValueError("MixedGoalConditionedDataset requires at least one file")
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
        if per_file_exclude is None:
            per_file_exclude = [None] * n

        self._subs: List[GoalConditionedLatentDataset] = []
        self._names: List[str] = []
        for i, (path, cams, ep_range, excl) in enumerate(
            zip(paths, per_file_cameras, episode_ranges, per_file_exclude)
        ):
            self._subs.append(
                sub_cls(
                    path=str(path),
                    cameras=cams if cams is not None else cameras,
                    action_horizon=action_horizon,
                    min_k=min_k,
                    max_k=max_k,
                    frameskip=frameskip,
                    action_keys=action_keys,
                    proprio_keys=proprio_keys,
                    in_memory=in_memory,
                    episode_range=ep_range,
                    exclude_episodes=excl,
                    max_dt_ratio=max_dt_ratio,
                    load_goal=load_goal,
                    proprio_history=proprio_history,
                    proprio_history_stride=proprio_history_stride,
                    seed=seed + i,  # decorrelate sub RNGs across the mixture
                    **(sub_kwargs or {}),
                )
            )
            self._names.append(path.name)

        first = self._subs[0]
        self.latent_shape = first.latent_shape      # None for image observations
        self.obs_shape = first.obs_shape            # what __getitem__ yields per view
        self.obs_key_cur = first._OBS_KEY_CUR
        self.load_goal = first.load_goal
        self.num_views = first.num_views
        self.proprio_dim = first.proprio_dim
        self.action_dim = first.action_dim
        self.norm_stats = self._combine_norm_stats()

        self._n = n
        self._base_seed = int(seed)
        self._rng: Optional[np.random.Generator] = None
        self._length = num_samples if num_samples is not None else sum(len(s) for s in self._subs)

    def _combine_norm_stats(self) -> Optional[Dict[str, list]]:
        """Pool sub-dataset stats weighted by sampling probability
        (``mean = Σ wᵢ mᵢ``, ``var = Σ wᵢ (σᵢ² + mᵢ²) − mean²``). ``None`` if any sub lacks stats."""
        sub_stats = [s.norm_stats for s in self._subs]
        if any(st is None for st in sub_stats):
            return None
        out: Dict[str, list] = {}
        for key in ("latent", "proprio", "action"):
            if f"{key}_mean" not in sub_stats[0]:
                continue  # image observations have no per-channel latent stats
            means = np.asarray([st[f"{key}_mean"] for st in sub_stats], dtype=np.float64)
            stds = np.asarray([st[f"{key}_std"] for st in sub_stats], dtype=np.float64)
            w = self._probs.reshape(-1, *([1] * (means.ndim - 1)))
            mean = (w * means).sum(axis=0)
            var = (w * (stds**2 + means**2)).sum(axis=0) - mean**2
            out[f"{key}_mean"] = mean.tolist()
            out[f"{key}_std"] = np.sqrt(np.maximum(var, 0.0)).tolist()
        return out

    def action_delta_stats(self) -> Dict[str, list]:
        """``GoalConditionedLatentDataset.action_delta_stats`` pooled over the mixture, weighted
        by sampling probability (same pooling as :meth:`_combine_norm_stats`)."""
        subs = [s.action_delta_stats() for s in self._subs]
        means = np.asarray([s["action_delta_mean"] for s in subs], dtype=np.float64)
        stds = np.asarray([s["action_delta_std"] for s in subs], dtype=np.float64)
        w = self._probs.reshape(-1, 1)
        mean = (w * means).sum(axis=0)
        var = (w * (stds**2 + means**2)).sum(axis=0) - mean**2
        return {"action_delta_mean": mean.tolist(),
                "action_delta_std": np.sqrt(np.maximum(var, 0.0)).tolist()}

    @staticmethod
    def _count_episodes(path: str) -> int:
        with open(Path(path) / "meta.json") as f:
            return len(json.load(f)["ep_len"])

    @classmethod
    def from_config(
        cls,
        config_path: str,
        cameras: Sequence[str],
        action_horizon: int,
        min_k: int,
        max_k: int,
        frameskip: int = 1,
        split: Optional[str] = None,
        val_on_train: bool = False,
        action_keys: Optional[Sequence[str]] = None,
        proprio_keys: Optional[Sequence[str]] = None,
        sub_cls: type = GoalConditionedLatentDataset,
        sub_kwargs: Optional[dict] = None,
        allow_empty: bool = False,
        **overrides,
    ) -> Optional["MixedGoalConditionedDataset"]:
        """Build a mixture from a YAML config (the same format the WM uses):
        ``files: [{path, prob, [val_episodes], [cameras], [exclude_episodes]}]`` + optional
        top-level ``cameras``. ``split`` is ``"train"``/``"val"``/``None``; for a held-out split
        each file's trailing ``val_episodes`` episodes form ``"val"``. The budget
        (``train_fraction`` / ``train_episodes`` / ``train_hours``)
        (top-level default and/or per file, default ``1.0``) keeps only the first that share of
        each file's training episodes — the data-scaling knob; ``"val"`` is unaffected.
        ``exclude_episodes``
        (per file; ints and/or ``"lo-hi"`` range strings, absolute indices) drops those episodes
        from every split. ``action_keys`` / ``proprio_keys`` (uniform across the mixture) select
        the state streams forming the action and proprio vectors; ``None`` uses the leader-stream
        / ``*_proprio`` defaults. ``sub_cls`` selects the per-directory dataset — the default
        reads stored DC-AE latents, ``policy.image_dataset.GoalConditionedImageDataset`` reads the
        recorded JPEGs instead; both go through THIS method, so the two observation modes get
        byte-identical splits and (given one seed) the identical ``(episode, t, g)`` stream.
        ``overrides`` forwards ``seed``, ``num_samples``, ``in_memory``, ``max_dt_ratio``,
        ``load_goal`` (``False`` for an unconditional policy), ``proprio_history`` /
        ``proprio_history_stride``.

        ``allow_empty`` returns ``None`` instead of raising when ``split="val"`` and no file sets
        ``val_episodes`` — the caller then trains without validation. It is off by default so a
        mistyped mixture still fails loudly instead of quietly dropping the val curve."""
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        default_cameras = cfg.get("cameras", cameras)
        entries = cfg["files"]
        paths = _resolve_data_root([e["path"] for e in entries])
        probs = [float(e["prob"]) for e in entries]
        per_file_cameras = [e.get("cameras", default_cameras) for e in entries]
        val_counts = [int(e.get("val_episodes", 0)) for e in entries]
        per_file_exclude = [e.get("exclude_episodes") for e in entries]
        budgets = _train_budgets(cfg)
        frac_modes = _train_fraction_modes(cfg)
        frac_seeds = _train_fraction_seeds(cfg)

        common = dict(
            cameras=cameras, action_horizon=action_horizon, min_k=min_k, max_k=max_k,
            frameskip=frameskip, action_keys=action_keys, proprio_keys=proprio_keys,
            sub_cls=sub_cls, sub_kwargs=sub_kwargs,
        )
        if val_on_train or split is None:
            # No held-out split: every file contributes all of its episodes, trimmed only
            # by the training budget (train and val then read the same subset).
            ranges, excludes = [], []
            for p, bud, fm, fs, ex in zip(paths, budgets, frac_modes, frac_seeds,
                                        per_file_exclude):
                if bud.is_full:
                    ranges.append(None); excludes.append(ex); continue
                rng_, extra = _train_episode_selection(
                    p.name, cls._count_episodes(str(p)), 0, bud, fm, fs, data_dir=p)
                ranges.append(rng_); excludes.append(merge_exclusions(ex, extra))
            return cls(paths=paths, probs=probs, per_file_cameras=per_file_cameras,
                       episode_ranges=ranges, per_file_exclude=excludes,
                       **common, **overrides)
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train', 'val', or None, got {split!r}")

        sel_paths, sel_probs, sel_cams, sel_ranges, sel_excl = [], [], [], [], []
        for path, prob, cams, vc, excl, bud, fmode, fseed in zip(
                paths, probs, per_file_cameras, val_counts, per_file_exclude, budgets,
                frac_modes, frac_seeds):
            total = cls._count_episodes(str(path))
            if vc < 0 or vc >= total:
                raise ValueError(f"val_episodes={vc} for {path.name} must be in [0, {total}).")
            if split == "train":
                rng_, extra = _train_episode_selection(path.name, total, vc, bud,
                                                       fmode, fseed, data_dir=path)
                sel_ranges.append(rng_)
                excl = merge_exclusions(excl, extra)
            else:  # "val"
                if vc == 0:
                    continue
                sel_ranges.append((total - vc, total))
            sel_paths.append(path)
            sel_probs.append(prob)
            sel_cams.append(cams)
            sel_excl.append(excl)
        if split == "val" and not sel_paths:
            # An empty val split is almost always a config slip (a typo'd val_episodes, a mixture
            # assembled from the wrong files), so it stays an error by default. ``allow_empty``
            # is how a caller says it genuinely wants no validation at all — e.g. training on
            # every episode of a small session — and gets back ``None`` to branch on rather than
            # a zero-length dataset, which would silently produce an empty DataLoader.
            if allow_empty:
                return None
            raise ValueError("No file has val_episodes > 0; the validation split is empty. "
                             "Set val_episodes on at least one file, use val_on_train: true, or "
                             "pass allow_empty=True to train without validation.")
        return cls(paths=sel_paths, probs=sel_probs, per_file_cameras=sel_cams,
                   episode_ranges=sel_ranges, per_file_exclude=sel_excl, **common, **overrides)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        if idx < 0:
            idx = self._length + idx
        if idx < 0 or idx >= self._length:
            raise IndexError(f"Index {idx} out of range for length {self._length}")
        if self._rng is None:
            self._rng = _worker_rng(self._base_seed)
        sub_idx = int(self._rng.choice(self._n, p=self._probs))
        item = self._subs[sub_idx][idx]  # sub samples its own (t, k)
        item["source"] = self._names[sub_idx]
        return item

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_rng"] = None
        return state
