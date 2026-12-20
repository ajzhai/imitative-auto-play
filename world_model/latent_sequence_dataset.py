from __future__ import annotations

import json
import os
from pathlib import Path
import zlib
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import yaml
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm


def _resolve_data_root(paths: Sequence) -> List[Path]:
    """Redirect dataset directories to ``$WM_DATA_ROOT`` when set (matching by basename,
    since dataset dirs are uniquely named under one common root). Lets the same configs —
    which store absolute paths — run on a machine where the data lives elsewhere (e.g. a
    cloud instance). With the env var unset, paths are used verbatim (local behavior)."""
    root = os.environ.get("WM_DATA_ROOT")
    return [Path(root) / Path(p).name if root else Path(p) for p in paths]


def _expand_episode_spec(spec) -> set:
    """Expand an episode-exclusion spec into a set of absolute episode indices.

    Each entry is an ``int`` or an inclusive ``"lo-hi"`` range string, so a contiguous
    block can be written compactly: ``[3, "141-164", 200]`` -> ``{3, 141..164, 200}``.
    ``None``/empty -> empty set.
    """
    out: set = set()
    for item in spec or ():
        if isinstance(item, str) and "-" in item.strip():
            lo, hi = item.split("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(item))
    return out


TRAIN_FRACTION_MODES = ("prefix", "random")

# The three mutually exclusive ways to say "train on less", in the order they are reported.
TRAIN_BUDGET_KEYS = ("train_fraction", "train_episodes", "train_hours")


class TrainBudget(NamedTuple):
    """One file's training-set budget: exactly one field is set, the others are ``None``.

    A named tuple rather than a bare tuple so that adding a budget kind cannot silently shift
    what an existing caller unpacks — every consumer names the field it wants.
    """

    fraction: Optional[float] = None
    episodes: Optional[int] = None
    hours: Optional[float] = None

    @property
    def is_full(self) -> bool:
        """True when this budget keeps every training episode, so no trimming is needed."""
        return (self.episodes is None and self.hours is None
                and (1.0 if self.fraction is None else self.fraction) >= 1.0)

    def describe(self) -> str:
        """The budget as it was written in the config, for log lines and error messages."""
        if self.episodes is not None:
            return f"train_episodes={self.episodes}"
        if self.hours is not None:
            return f"train_hours={self.hours:g}"
        return f"train_fraction={self.fraction:g}"


def _entry_train_budget(cfg: dict, entry: dict) -> TrainBudget:
    """One file's training-set budget. Exactly one of its fields is not ``None``.

    Three ways to say "train on less", all per file (like ``val_episodes``) and all accepting a
    top-level default with a per-file override:

      ``train_fraction: 0.2``   that share of the file's training episodes
      ``train_episodes: 50``    that many of them, whatever the file's size
      ``train_hours: 2``        episodes in order until their combined duration reaches 2 h

    A per-file key overrides a top-level one of any kind, so a mixture can mix the three; naming
    more than one in the same scope is a contradiction and raises.
    """
    def pick(scope: dict, what: str) -> TrainBudget:
        named = {k: scope.get(k) for k in TRAIN_BUDGET_KEYS if scope.get(k) is not None}
        if len(named) > 1:
            shown = ", ".join(f"{k}={v}" for k, v in named.items())
            raise ValueError(f"{what} sets {shown}; pick one"
                             + ("" if scope is entry else " (or override per file)") + ".")
        if "train_episodes" in named:
            return TrainBudget(episodes=int(named["train_episodes"]))
        if "train_hours" in named:
            return TrainBudget(hours=float(named["train_hours"]))
        if "train_fraction" in named:
            return TrainBudget(fraction=float(named["train_fraction"]))
        return TrainBudget()  # all None: nothing named in this scope

    per_file = pick(entry, f"file {entry.get('path')!r}")
    if per_file != TrainBudget():
        return per_file
    top = pick(cfg, "the mixture config")
    return top if top != TrainBudget() else TrainBudget(fraction=1.0)


def _entry_train_fraction(cfg: dict, entry: dict) -> float:
    """Back-compat shim: the file's ``train_fraction`` (``1.0`` when it uses another budget)."""
    frac = _entry_train_budget(cfg, entry).fraction
    return 1.0 if frac is None else frac


def _entry_train_fraction_mode(cfg: dict, entry: dict) -> str:
    """How the training budget picks episodes: ``"prefix"`` (default) or ``"random"``.

    Governs all three budgets. With ``train_hours`` under ``random`` the episodes are visited in
    one seeded permutation until the hours are reached, so those subsets nest across hour budgets;
    the count-based budgets draw an independent subset per size and do not."""
    mode = str(entry.get("train_fraction_mode", cfg.get("train_fraction_mode", "prefix")))
    if mode not in TRAIN_FRACTION_MODES:
        raise ValueError(f"train_fraction_mode must be one of {TRAIN_FRACTION_MODES}, got {mode!r}.")
    return mode


def _entry_train_fraction_seed(cfg: dict, entry: dict) -> int:
    """Seed for ``train_fraction_mode: random`` (top-level default, per-file override)."""
    return int(entry.get("train_fraction_seed", cfg.get("train_fraction_seed", 0)))


def _train_budgets(cfg: dict) -> List[TrainBudget]:
    """``_entry_train_budget`` for every file in a mixture config, in config order."""
    return [_entry_train_budget(cfg, e) for e in cfg["files"]]


def _train_fraction_modes(cfg: dict) -> List[str]:
    return [_entry_train_fraction_mode(cfg, e) for e in cfg["files"]]


def _train_fraction_seeds(cfg: dict) -> List[int]:
    return [_entry_train_fraction_seed(cfg, e) for e in cfg["files"]]


def episode_durations(path) -> np.ndarray:
    """Per-episode duration in SECONDS, in episode order.

    Duration is ``ep_len * median(dt)`` — recorded frames times that episode's own median frame
    interval — rather than the wall-clock span ``timestamps[-1] - timestamps[0]``. The two agree
    to within 1.3% on every dataset here except the 30 Hz bottles teleop, where the span runs
    5.3% higher because it credits dropped-frame gaps as elapsed recording time. Counting frames
    instead keeps "hours of data" proportional to the number of samples a run actually sees, and
    makes the budget monotone in ``ep_len``.

    Taking the median *per episode* also means this is correct whether the directory's timestamps
    are absolute or restart at each episode (``timestamp_origin: episode_start``), since only
    within-episode differences are ever used.
    """
    p = Path(path)
    with open(p / "meta.json") as f:
        meta = json.load(f)
    ep_len = np.asarray(meta["ep_len"], dtype=np.int64)
    ep_offset = np.asarray(meta["ep_offset"], dtype=np.int64)
    ts_path = p / "timestamps.npy"
    if not ts_path.exists():
        raise ValueError(
            f"train_hours needs {ts_path}, which is missing — episode durations cannot be known "
            f"without per-frame capture times. Re-run data_prep/preprocess_latents.py (or "
            f"data_prep/prepare_image_dataset.py) on {p}, or budget with train_episodes instead."
        )
    ts = np.load(ts_path)
    if len(ts) != int(ep_len.sum()):
        raise ValueError(f"{ts_path} has {len(ts)} rows but meta.json's ep_len sums to "
                         f"{int(ep_len.sum())}; {p} is inconsistent.")
    # NaN for an episode too short to have an interval of its own; filled from the file's median
    # below, so a stray 1-frame episode cannot poison the budget.
    med = np.asarray([float(np.median(np.diff(ts[o:o + l].astype(np.int64)))) if l >= 2 else np.nan
                      for o, l in zip(ep_offset, ep_len)], dtype=np.float64)
    if np.isnan(med).any():
        med = np.where(np.isnan(med), np.nanmedian(med) if np.isfinite(med).any() else 0.0, med)
    return ep_len.astype(np.float64) * med / 1e9


def _n_train_episodes(name: str, total: int, val_count: int, budget: TrainBudget) -> int:
    """How many episodes the *train* split keeps for one file, for a count-based budget.

    The trailing ``val_count`` episodes are held out for validation; the budget then applies to
    the remainder — either ``fraction`` of it (rounded to the nearest episode) or an absolute
    ``episodes`` count. Never below 1, and never more than the file actually has: asking for more
    episodes than exist is clamped with a warning rather than failing, so one small file cannot
    break a mixture. ``train_hours`` is resolved in ``_train_episode_selection`` instead, because
    the count it implies depends on the order the episodes are visited in.
    """
    n_train = total - val_count
    if budget.episodes is not None:
        if budget.episodes < 1:
            raise ValueError(f"train_episodes={budget.episodes} for {name} must be >= 1.")
        if budget.episodes > n_train:
            print(f"[data] {name}: train_episodes={budget.episodes} exceeds the {n_train} "
                  f"training episodes this file has — using all {n_train}.", flush=True)
        return min(n_train, int(budget.episodes))
    fraction = budget.fraction
    if fraction is None or not (0.0 < fraction <= 1.0):
        raise ValueError(f"train_fraction={fraction} for {name} must be in (0, 1].")
    return min(n_train, max(1, round(fraction * n_train)))


def _n_train_episodes_for_hours(name: str, n_train: int, hours: float, order: np.ndarray,
                                durations: np.ndarray) -> int:
    """How many of ``order`` to take so their combined duration reaches ``hours``.

    "Until the budget is surpassed": the smallest count whose cumulative duration is >= the
    target, so the realized duration is always >= ``hours`` unless the file runs out (clamped
    with a warning, like ``train_episodes``). At least one episode is always kept.
    """
    if not hours > 0:
        raise ValueError(f"train_hours={hours} for {name} must be > 0.")
    target = float(hours) * 3600.0
    cum = np.cumsum(durations[order])
    if cum[-1] < target:
        print(f"[data] {name}: train_hours={hours:g} exceeds the {cum[-1] / 3600:.2f} h of "
              f"training data this file has — using all {n_train} episodes.", flush=True)
        return n_train
    # First index whose running total reaches the target; +1 because it is a count.
    return min(n_train, int(np.searchsorted(cum, target, side="left")) + 1)


def _train_episode_selection(name: str, total: int, val_count: int,
                             budget: TrainBudget, mode: str = "prefix", seed: int = 0,
                             *, data_dir=None
                             ) -> Tuple[Tuple[int, int], Set[int]]:
    """Which episodes the *train* split keeps, as ``(episode_range, extra_excluded)``.

    Two ways to spend the budget over the ``total - val_count`` training episodes:

      ``prefix`` (default) keeps the FIRST share — ``((0, n_keep), {})``. Contiguous in episode
      order, so a 20% run is a strict subset of a 40% run, but it inherits whatever ordering the
      recording session had (a drifting scene, a warming-up operator, one task variant recorded
      first...).

      ``random`` keeps a uniform random subset of the same size, expressed as the full train
      range minus the episodes not drawn — reusing ``exclude_episodes``, so nothing downstream
      needs to know. Representative of the whole session, at the cost of nested subsets.

    ``train_hours`` is resolved here rather than in ``_n_train_episodes`` because the count it
    implies depends on which episodes are visited: it walks the episodes in the mode's own order
    (config order for ``prefix``, the seeded shuffle for ``random``) and stops once their
    combined duration reaches the target. Note that an hours budget under ``random`` DOES give
    nested subsets — it draws one permutation and takes a prefix of it, so a 1 h subset is
    contained in the 2 h one — which the count-based budgets under ``random`` do not.

    The subset is a deterministic function of ``(seed, file name)``: identical in the train
    build, the val build, every DataLoader worker, the episode selectors used by eval, and any
    later rerun — and stable when other files are added to or removed from the mixture. The val
    split is never touched by any budget, so runs at different budgets stay comparable, and a
    file's own ``exclude_episodes`` still applies on top. Budgets are counted BEFORE
    ``exclude_episodes``, so an excluded episode inside the kept range still consumes budget.
    """
    n_train = total - val_count
    if mode not in TRAIN_FRACTION_MODES:
        raise ValueError(f"train_fraction_mode must be one of {TRAIN_FRACTION_MODES}, got {mode!r}.")
    if n_train < 1:
        raise ValueError(f"{name} has no training episodes ({total} total, {val_count} held out).")
    described = budget.describe()

    # Stable per-file stream: crc32 of the name (Python's hash() is salted per process, so it
    # would pick a different subset in every worker).
    rng = (np.random.default_rng([int(seed), zlib.crc32(name.encode())])
           if mode == "random" else None)

    if budget.hours is not None:
        if data_dir is None:
            raise ValueError(f"train_hours for {name} needs the data directory to read episode "
                             f"durations from; _train_episode_selection was called without "
                             f"data_dir=.")
        durations = episode_durations(data_dir)
        if len(durations) != total:
            raise ValueError(f"{name}: {len(durations)} episode durations for {total} episodes.")
        durations = durations[:n_train]  # the train split is the LEADING episodes
        order = np.arange(n_train) if rng is None else rng.permutation(n_train)
        n_keep = _n_train_episodes_for_hours(name, n_train, budget.hours, order, durations)
        kept_idx = np.sort(order[:n_keep])
        realized = float(durations[kept_idx].sum()) / 3600.0
        described = f"{described} ({realized:.2f} h realized)"
    else:
        n_keep = _n_train_episodes(name, total, val_count, budget)
        kept_idx = None  # prefix-or-choice, resolved below

    if n_keep >= n_train:
        return (0, n_train), set()  # nothing trimmed; stay quiet (the common case)
    if mode == "prefix":
        print(f"[data] {name}: {described} -> first {n_keep}/{n_train} train episodes", flush=True)
        return (0, n_keep), set()
    if kept_idx is None:  # count-based budget: draw the subset directly (unchanged behavior)
        kept_idx = np.sort(rng.choice(n_train, size=n_keep, replace=False))
    dropped = set(range(n_train)) - set(int(i) for i in kept_idx)
    shown = ", ".join(str(int(i)) for i in kept_idx[:8]) + (", ..." if n_keep > 8 else "")
    print(f"[data] {name}: {described} mode=random seed={seed} -> "
          f"{n_keep}/{n_train} train episodes [{shown}]", flush=True)
    return (0, n_train), dropped


def merge_exclusions(spec, extra: Set[int]):
    """A file's ``exclude_episodes`` spec plus extra absolute indices (``None`` when both empty).

    ``_expand_episode_spec`` accepts ints and ``"lo-hi"`` strings, so appending plain ints to the
    configured spec is enough — and keeps the config's own entries visible in error messages.
    """
    if not extra:
        return spec
    return list(spec or ()) + sorted(int(i) for i in extra)


def _load_timestamps(path: Path) -> np.ndarray:
    """Per-frame capture times (ns) of a preprocessed directory, written by
    ``data_prep/preprocess_latents.py``. Required by ``max_dt_ratio``."""
    ts_path = Path(path) / "timestamps.npy"
    if not ts_path.exists():
        raise ValueError(
            f"max_dt_ratio needs {ts_path}, which is missing. Re-run "
            f"data_prep/preprocess_latents.py on {path}, or unset max_dt_ratio."
        )
    return np.load(ts_path)


def _gap_free_starts(ep_times: np.ndarray, raw_span: int, max_dt_ratio: float) -> np.ndarray:
    """Boolean mask over an episode's clip starts: True where the clip spans no dt gap.

    A clip starting at episode-local ``i`` covers frames ``[i, i + raw_span)``, i.e. the
    ``raw_span - 1`` intervals ``d[i : i + raw_span - 1]``. It is rejected if any of them
    exceeds ``max_dt_ratio`` x the episode's median interval. The mask has one entry per
    valid start, matching ``range(0, len(ep_times) - raw_span + 1)``.
    """
    d = np.diff(ep_times.astype(np.int64))
    bad = d > max_dt_ratio * np.median(d)
    # Prefix sums give each window's bad-interval count in one pass.
    cum = np.concatenate([[0], np.cumsum(bad)])
    w = raw_span - 1
    n_starts = len(ep_times) - raw_span + 1
    return (cum[w : w + n_starts] - cum[:n_starts]) == 0


# State streams composing the proprio / action vectors (order matters). These are the
# defaults; both are configurable per dataset (``proprio_keys`` / ``action_keys``), since
# stream names differ between datasets — e.g. ("left_arm_state", "left_ee_state",
# "right_arm_state", "right_ee_state") for proprio and the matching ``*_action`` streams,
# or ("left_command_state", "right_command_state") instead of the leader streams.
PROPRIO_KEYS = ("left_arm_proprio", "right_arm_proprio")
ACTION_KEYS = ("left_arm_leader", "right_arm_leader", "left_eef_leader", "right_eef_leader")


class LatentSequenceDataset(Dataset):
    """Sequences of pre-encoded DC-AE latents + proprio + (chunked) actions.

    Reads a preprocessed dataset *directory* produced by
    ``data_prep/preprocess_latents.py``:

        ``<dir>/latents/<camera>.npy``  ``(N, C, h, w)`` float32, contiguous
        ``<dir>/state/<name>.npy``      ``(N, K)`` float32
        ``<dir>/meta.json``             index (ep_len/ep_offset/episode_ids) + shapes

    Each item is a clip of ``num_hist + num_pred`` steps sampled at stride
    ``frameskip`` from a single episode:

        ``latents``: ``(num_steps, V, C, h, w)`` float32
        ``proprio``: ``(num_steps, proprio_dim)`` float32
        ``action`` : ``(num_steps, frameskip * action_dim)`` float32
                     (step k = concat of the ``frameskip`` raw actions at frames
                      ``[f_k, f_k + frameskip)`` — "action chunking")

    Contiguous ``.npy`` storage means ``in_memory=False`` simply memory-maps the
    latents (``np.load(..., mmap_mode="r")``): reading a clip touches only its few
    rows from disk / the OS page cache — no chunk-read amplification. ``in_memory``
    loads them fully into RAM instead. proprio/action (small) are always resident.
    Arrays are cached at class level so the train/val splits — and forked DataLoader
    workers (copy-on-write / shared mmap) — share one copy.
    """

    _LATENT_CACHE: dict = {}
    _STREAM_CACHE: dict = {}
    _LOAD_BLOCK = 50_000  # rows per block for the in-memory copy (progress bar)

    @staticmethod
    def _latents_npy(root: Path, camera: str) -> Path:
        return root / "latents" / f"{camera}.npy"

    @classmethod
    def _load_latents(cls, root: Path, camera: str, in_memory: bool):
        key = (root, camera, in_memory)
        cached = cls._LATENT_CACHE.get(key)
        if cached is not None:
            return cached
        mm = np.load(cls._latents_npy(root, camera), mmap_mode="r")
        if not in_memory:
            arr = mm  # memmap — lazy per-row reads, OS-page-cached
        else:
            n = mm.shape[0]
            arr = np.empty(mm.shape, dtype=np.float32)
            blk = cls._LOAD_BLOCK
            for i in tqdm(
                range(0, n, blk),
                desc=f"  load {root.name}:{camera}",
                unit="blk",
                total=(n + blk - 1) // blk,
                leave=False,
            ):
                arr[i : i + blk] = mm[i : i + blk]
            del mm
        cls._LATENT_CACHE[key] = arr
        return arr

    @classmethod
    def _load_stream(cls, root: Path, keys: Sequence[str], name: str) -> np.ndarray:
        # Keys are part of the cache identity: the same root can be loaded with
        # different action_keys, which must not alias to one cached array.
        cache_key = (root, name, tuple(keys))
        cached = cls._STREAM_CACHE.get(cache_key)
        if cached is not None:
            return cached
        arr = np.concatenate(
            [np.load(root / "state" / f"{k}.npy").astype(np.float32) for k in keys],
            axis=1,
        )
        cls._STREAM_CACHE[cache_key] = arr
        return arr

    def __init__(
        self,
        path: str,
        cameras: Sequence[str],
        num_hist: int,
        num_pred: int,
        frameskip: int,
        episode_range: Optional[Tuple[int, int]] = None,
        in_memory: bool = True,
        action_keys: Optional[Sequence[str]] = None,
        proprio_keys: Optional[Sequence[str]] = None,
        exclude_episodes=None,
        max_dt_ratio: Optional[float] = None,
    ) -> None:
        self.path = Path(path)
        self.cameras: Tuple[str, ...] = tuple(cameras)
        self.num_hist = num_hist
        self.num_pred = num_pred
        self.frameskip = frameskip
        self.num_steps = num_hist + num_pred
        self.in_memory = in_memory
        # State streams forming the action / proprio vectors (defaults: leader and
        # *_proprio streams; both are dataset-dependent).
        self.action_keys: Tuple[str, ...] = (
            tuple(action_keys) if action_keys is not None else ACTION_KEYS
        )
        self.proprio_keys: Tuple[str, ...] = (
            tuple(proprio_keys) if proprio_keys is not None else PROPRIO_KEYS
        )
        # Absolute episode indices dropped from sampling (no data copy — these episodes
        # simply contribute no clip starts). Accepts ints and "lo-hi" range strings.
        self.excluded_episodes = _expand_episode_spec(exclude_episodes)
        # Recording drops frames, so consecutive rows are not always one frame interval
        # apart. A clip spanning a gap covers several times the normal timestep while
        # looking exactly like a normal one, which teaches the model that the same action
        # produces wildly different motion. When set, clips whose span contains an
        # interval above ``max_dt_ratio`` x the episode median are dropped.
        self.max_dt_ratio = max_dt_ratio

        with open(self.path / "meta.json") as f:
            meta = json.load(f)
        ep_len = self._ep_len = np.asarray(meta["ep_len"], dtype=np.int64)
        ep_offset = self._ep_offset = np.asarray(meta["ep_offset"], dtype=np.int64)
        available = set(meta["cameras"])
        missing = [c for c in self.cameras if c not in available]
        if missing:
            raise ValueError(
                f"Cameras {missing!r} not in {self.path}. Available: {sorted(available)}."
            )
        self.latent_shape: Tuple[int, int, int] = tuple(int(x) for x in meta["latent_shape"])

        # proprio/action are small -> always resident; latents are large -> resident
        # only when in_memory, else memory-mapped (lazy reads in __getitem__).
        self._proprio = self._load_stream(self.path, self.proprio_keys, "proprio")
        self._action = self._load_stream(self.path, self.action_keys, "action")
        self._latents = [
            self._load_latents(self.path, c, in_memory) for c in self.cameras
        ]

        self.num_views = len(self.cameras)
        self.proprio_dim = self._proprio.shape[1]
        self.action_dim = self._action.shape[1]
        self.effective_action_dim = self.frameskip * self.action_dim
        self.norm_stats = self._load_norm_stats()

        # Valid clip starts (global frame index): the clip needs num_steps frames
        # at stride frameskip plus a full frameskip-action chunk for the last one,
        # i.e. a raw span of num_steps * frameskip frames inside one episode.
        n_ep = len(ep_len)
        oob = sorted(e for e in self.excluded_episodes if e < 0 or e >= n_ep)
        if oob:
            raise ValueError(
                f"exclude_episodes {oob} out of range [0, {n_ep}) for {self.path.name}."
            )

        raw_span = self.num_steps * self.frameskip
        timestamps = _load_timestamps(self.path) if self.max_dt_ratio else None
        starts: List[int] = []
        n_gap_dropped = 0
        for ep_idx, (length, offset) in enumerate(zip(ep_len, ep_offset)):
            if ep_idx in self.excluded_episodes:
                continue
            if episode_range is not None:
                lo, hi = episode_range
                if ep_idx < lo or ep_idx >= hi:
                    continue
            last_start = int(offset) + int(length) - raw_span
            if last_start < int(offset):
                continue
            ep_starts = range(int(offset), last_start + 1)
            if timestamps is not None:
                keep = _gap_free_starts(
                    timestamps[int(offset) : int(offset) + int(length)],
                    raw_span,
                    self.max_dt_ratio,
                )
                n_gap_dropped += len(ep_starts) - int(keep.sum())
                starts.extend(int(offset) + i for i in np.flatnonzero(keep))
            else:
                starts.extend(ep_starts)
        if timestamps is not None:
            print(
                f"[data] {self.path.name}: dropped {n_gap_dropped:,} clip start(s) "
                f"spanning a dt gap > {self.max_dt_ratio:g}x the episode median",
                flush=True,
            )
        if not starts:
            raise ValueError(
                f"No valid clips in {self.path} for num_steps={self.num_steps}, "
                f"frameskip={frameskip}, episode_range={episode_range}, "
                f"exclude_episodes={sorted(self.excluded_episodes)}."
            )
        self._starts = np.asarray(starts, dtype=np.int64)

    def _proprio_delta_stats(self) -> Dict[str, list]:
        """Per-channel mean/std of the one-step (``frameskip``) proprio delta, taken
        within episodes over the whole directory (not just this split's episodes, so
        train and val share one scale).

        This sets the scale of the delta-parameterized proprio state
        (``model.proprio_delta``): consecutive proprio differs by far less than the
        absolute spread, so the delta must be standardized or the diffusion noise
        swamps it. Computed here rather than in preprocess so existing datasets work
        without re-encoding — proprio is small and always resident.
        """
        p = self._proprio
        fs = self.frameskip
        idx = np.concatenate(
            [np.arange(o, o + l - fs) for o, l in zip(self._ep_offset, self._ep_len) if l > fs]
        )
        d = p[idx + fs].astype(np.float64) - p[idx].astype(np.float64)
        return {"proprio_delta_mean": d.mean(axis=0).tolist(),
                "proprio_delta_std": d.std(axis=0).tolist()}

    def _load_norm_stats(self) -> Optional[Dict[str, list]]:
        """Normalization stats from ``stats.json`` (written by preprocess), arranged
        to match the tensor layouts of ``__getitem__``; ``None`` if absent.

        ``latent_mean``/``latent_std`` are ``(V, C)`` nested lists ordered like
        ``self.cameras``; proprio/action stats are flat lists in stream-key order,
        with action stats tiled ``frameskip`` times (chunked-action layout).
        """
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
            **self._proprio_delta_stats(),
            "action_mean": cat(self.action_keys, "mean") * self.frameskip,
            "action_std": cat(self.action_keys, "std") * self.frameskip,
        }

    def __len__(self) -> int:
        return self._starts.shape[0]

    def clip_frames(self, idx: int) -> np.ndarray:
        """Global frame indices for clip ``idx`` (``start + k*frameskip``)."""
        s = int(self._starts[idx])
        return s + np.arange(self.num_steps, dtype=np.int64) * self.frameskip

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        frames = self.clip_frames(idx)

        # Each ``lat`` is a RAM array (in_memory) or a memmap (lazy); fancy-indexing
        # returns a small ndarray copy of just the requested rows either way.
        latents = np.stack([lat[frames] for lat in self._latents], axis=1)  # (T,V,C,h,w)
        proprio = self._proprio[frames]  # (T, proprio_dim)

        # Action chunking: per step, concat the frameskip raw actions that follow.
        chunk_idx = frames[:, None] + np.arange(self.frameskip, dtype=np.int64)[None, :]
        action = self._action[chunk_idx].reshape(self.num_steps, -1)  # (T, fs*action_dim)

        return {
            "latents": torch.from_numpy(np.ascontiguousarray(latents, dtype=np.float32)),
            "proprio": torch.from_numpy(np.ascontiguousarray(proprio, dtype=np.float32)),
            "action": torch.from_numpy(np.ascontiguousarray(action, dtype=np.float32)),
        }


class MixedLatentSequenceDataset(Dataset):
    """Probabilistic mixture over several ``LatentSequenceDataset`` directories.

    Each item picks a file by its (normalized) probability, then a uniform-random
    clip within it. Mirrors ``autoencoder/mixed_hdf5_jpeg_dataset.py``'s ``MixedHDF5JPEGImagePairDataset``: stochastic
    per-item sampling, per-worker RNG, and a config-driven per-file held-out
    validation split.
    """

    def __init__(
        self,
        paths: Sequence[str],
        probs: Sequence[float],
        cameras: Sequence[str],
        num_hist: int,
        num_pred: int,
        frameskip: int,
        per_file_cameras: Optional[Sequence[Optional[Sequence[str]]]] = None,
        episode_ranges: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
        num_samples: Optional[int] = None,
        seed: int = 42,
        in_memory: bool = True,
        action_keys: Optional[Sequence[str]] = None,
        proprio_keys: Optional[Sequence[str]] = None,
        per_file_exclude: Optional[Sequence] = None,
        max_dt_ratio: Optional[float] = None,
    ) -> None:
        paths = [Path(p) for p in paths]
        n = len(paths)
        if n == 0:
            raise ValueError("MixedLatentSequenceDataset requires at least one file")
        if len(probs) != n:
            raise ValueError(f"probs ({len(probs)}) must align with paths ({n})")
        prob_arr = np.asarray(probs, dtype=np.float64)
        if prob_arr.sum() == 0:
            prob_arr += 1e-8
        if np.any(prob_arr < 0) or prob_arr.sum() <= 0:
            raise ValueError("probabilities must be non-negative and sum to > 0")
        self._probs = prob_arr / prob_arr.sum()

        if per_file_cameras is None:
            per_file_cameras = [cameras] * n
        if episode_ranges is None:
            episode_ranges = [None] * n
        if per_file_exclude is None:
            per_file_exclude = [None] * n

        self._subs: List[LatentSequenceDataset] = []
        self._names: List[str] = []
        for path, cams, ep_range, excl in zip(
            paths, per_file_cameras, episode_ranges, per_file_exclude
        ):
            self._subs.append(
                LatentSequenceDataset(
                    path=str(path),
                    cameras=cams if cams is not None else cameras,
                    num_hist=num_hist,
                    num_pred=num_pred,
                    frameskip=frameskip,
                    episode_range=ep_range,
                    in_memory=in_memory,
                    action_keys=action_keys,
                    proprio_keys=proprio_keys,
                    exclude_episodes=excl,
                    max_dt_ratio=max_dt_ratio,
                )
            )
            self._names.append(path.name)

        # Shapes/dims are shared across files; expose the first sub-dataset's.
        first = self._subs[0]
        self.latent_shape = first.latent_shape
        self.num_views = first.num_views
        self.proprio_dim = first.proprio_dim
        self.action_dim = first.action_dim
        self.effective_action_dim = first.effective_action_dim
        self.norm_stats = self._combine_norm_stats()

        self._n = n
        self._base_seed = int(seed)
        self._rng: Optional[np.random.Generator] = None
        self._length = (
            num_samples if num_samples is not None else sum(len(s) for s in self._subs)
        )

    def _combine_norm_stats(self) -> Optional[Dict[str, list]]:
        """Mixture stats: pool the sub-dataset stats weighted by sampling probability
        (``mean = Σ wᵢ mᵢ``, ``var = Σ wᵢ (σᵢ² + mᵢ²) − mean²`` — the moments of the
        sampling distribution the model actually trains on). ``None`` if any sub
        lacks a ``stats.json``."""
        sub_stats = [s.norm_stats for s in self._subs]
        if any(st is None for st in sub_stats):
            return None
        out: Dict[str, list] = {}
        for key in ("latent", "proprio", "action", "proprio_delta"):
            means = np.asarray([st[f"{key}_mean"] for st in sub_stats], dtype=np.float64)
            stds = np.asarray([st[f"{key}_std"] for st in sub_stats], dtype=np.float64)
            w = self._probs.reshape(-1, *([1] * (means.ndim - 1)))
            mean = (w * means).sum(axis=0)
            var = (w * (stds**2 + means**2)).sum(axis=0) - mean**2
            out[f"{key}_mean"] = mean.tolist()
            out[f"{key}_std"] = np.sqrt(np.maximum(var, 0.0)).tolist()
        return out

    # ── config ────────────────────────────────────────────────────────────────

    @staticmethod
    def _count_episodes(path: str) -> int:
        with open(Path(path) / "meta.json") as f:
            return len(json.load(f)["ep_len"])

    @classmethod
    def from_config(
        cls,
        config_path: str,
        cameras: Sequence[str],
        num_hist: int,
        num_pred: int,
        frameskip: int,
        split: Optional[str] = None,
        val_on_train: bool = False,
        action_keys: Optional[Sequence[str]] = None,
        proprio_keys: Optional[Sequence[str]] = None,
        **overrides,
    ) -> "MixedLatentSequenceDataset":
        """Build a mixture from a YAML config.

        Config: ``files: [{path, prob, [val_episodes], [cameras], [exclude_episodes]}]``
        with an optional top-level ``cameras`` default. ``path`` is a preprocess output
        *directory*. ``split`` is ``"train"``, ``"val"``, or ``None`` (full range).
        For a held-out split, each file's trailing ``val_episodes`` episodes form
        ``"val"`` and the rest ``"train"``; files with ``val_episodes == 0`` are
        dropped from ``"val"``. ``train_fraction`` / ``train_episodes`` / ``train_hours``
        (one of them, top-level default and/or per file; default ``train_fraction: 1.0``) is the
        data-scaling budget, spent per file; ``"val"`` is unaffected by all three. ``exclude_episodes`` (per file; ints and/or ``"lo-hi"``
        range strings, absolute indices) drops those episodes from *both* splits — no
        data copy, they just never contribute clips. ``action_keys`` / ``proprio_keys``
        (uniform across the mixture) select the state streams forming the action and
        proprio vectors; ``None`` uses the leader-stream / ``*_proprio`` defaults.
        ``overrides`` forwards ``seed``, ``num_samples``, ``in_memory``,
        ``max_dt_ratio`` to the constructor.
        """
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
            cameras=cameras, num_hist=num_hist, num_pred=num_pred, frameskip=frameskip,
            action_keys=action_keys, proprio_keys=proprio_keys,
        )

        if val_on_train or split is None:
            # No held-out split: every file contributes all of its episodes, trimmed only
            # by the training budget (train and val then read the same subset).
            ranges, excludes = [], []
            for p, bud, fm, fs, ex in zip(paths, budgets, frac_modes, frac_seeds,
                                        per_file_exclude):
                if bud.is_full:
                    ranges.append(None)
                    excludes.append(ex)
                    continue
                rng_, extra = _train_episode_selection(
                    p.name, cls._count_episodes(str(p)), 0, bud, fm, fs, data_dir=p)
                ranges.append(rng_)
                excludes.append(merge_exclusions(ex, extra))
            return cls(
                paths=paths, probs=probs, per_file_cameras=per_file_cameras,
                episode_ranges=ranges, per_file_exclude=excludes,
                **common, **overrides,
            )
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train', 'val', or None, got {split!r}")

        sel_paths, sel_probs, sel_cams, sel_ranges, sel_excl = [], [], [], [], []
        for path, prob, cams, vc, excl, bud, fmode, fseed in zip(
            paths, probs, per_file_cameras, val_counts, per_file_exclude, budgets,
            frac_modes, frac_seeds
        ):
            total = cls._count_episodes(str(path))
            if vc < 0 or vc >= total:
                raise ValueError(
                    f"val_episodes={vc} for {path.name} must be in [0, {total})."
                )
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
            raise ValueError(
                "No file has val_episodes > 0; the validation split is empty."
            )
        return cls(
            paths=sel_paths, probs=sel_probs, per_file_cameras=sel_cams,
            episode_ranges=sel_ranges, per_file_exclude=sel_excl, **common, **overrides,
        )

    # ── sampling ───────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return self._length

    def _make_rng(self) -> np.random.Generator:
        worker = torch.utils.data.get_worker_info()
        worker_id = 0 if worker is None else worker.id
        seed = (
            (self._base_seed * 1_000_003)
            ^ (worker_id * 9176)
            ^ (torch.initial_seed() & 0xFFFFFFFF)
        )
        return np.random.default_rng(seed)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        if idx < 0:
            idx = self._length + idx
        if idx < 0 or idx >= self._length:
            raise IndexError(f"Index {idx} out of range for length {self._length}")
        if self._rng is None:
            self._rng = self._make_rng()
        sub_idx = int(self._rng.choice(self._n, p=self._probs))
        sub = self._subs[sub_idx]
        clip_idx = int(self._rng.integers(0, len(sub)))
        item = sub[clip_idx]
        item["source"] = self._names[sub_idx]
        return item

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_rng"] = None
        return state


# ── split helper (moved from the original bc/distill_data.py; used by world_model/evaluate.py) ──
def episodes_for_split(mixture_config: str, split: str = "train") -> Tuple[List[dict], List[str]]:
    """Episodes of a mixture-config split, MuJoCo-free (mirrors ``sim_eval.held_out_episodes``).

    ``split``: ``"train"`` = leading ``total - val_episodes`` per file, trimmed to the file's
    budget (``train_fraction`` / ``train_episodes`` / ``train_hours``), ``"val"`` = trailing
    ``val_episodes``, ``"all"`` = every episode; per-file ``exclude_episodes`` (absolute indices,
    ints and/or ``"lo-hi"`` strings) are dropped from either split. Each episode dict:
    ``{episode_id, wm_latents_dir, ep_offset, ep_len}``. Also returns the camera list (from the
    first file's ``meta.json``), which defines the view order ``V``.
    """
    assert split in ("train", "val", "all"), split
    with open(mixture_config) as f:
        cfg = yaml.safe_load(f)
    episodes: List[dict] = []
    cameras = None
    for entry in cfg["files"]:
        wm_dir = _resolve_data_root([entry["path"]])[0]  # honors $WM_DATA_ROOT
        with open(wm_dir / "meta.json") as f:
            meta = json.load(f)
        if cameras is None:
            cameras = list(meta["cameras"])
        ids, ep_len, ep_off = meta["episode_ids"], meta["ep_len"], meta["ep_offset"]
        n = len(ids)
        vc = int(entry.get("val_episodes", 0))
        excluded = _expand_episode_spec(entry.get("exclude_episodes"))
        oob = sorted(e for e in excluded if e < 0 or e >= n)
        if oob:
            raise ValueError(f"exclude_episodes {oob} out of range [0, {n}) for {wm_dir.name}.")
        if split == "train":
            (lo, hi), extra = _train_episode_selection(
                wm_dir.name, n, vc, _entry_train_budget(cfg, entry),
                _entry_train_fraction_mode(cfg, entry),
                _entry_train_fraction_seed(cfg, entry), data_dir=wm_dir)
            idxs, excluded = range(lo, hi), excluded | extra
        elif split == "val":
            idxs = range(n - vc, n)
        else:
            idxs = range(0, n)
        for k in idxs:
            if k in excluded:
                continue
            episodes.append({"episode_id": ids[k], "wm_latents_dir": str(wm_dir),
                             "ep_offset": int(ep_off[k]), "ep_len": int(ep_len[k])})
    if not episodes:
        raise ValueError(f"No {split!r} episodes in {mixture_config}")
    return episodes, cameras
