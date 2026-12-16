"""Goal-conditioned dataset over the RECORDED CAMERA FRAMES instead of DC-AE latents.

Same items, same episodes, same splits, same ``(t, goal)`` sampling as
``policy.dataset.GoalConditionedLatentDataset`` — only the observation is different:

    cur_images  (V, 3, S, S) uint8      goal_images (V, 3, S, S) uint8
    cur_proprio (Dp,)                   goal_proprio (Dp,)
    actions     (T_a, Da)               raw, unnormalized

It subclasses the latent dataset and overrides only the three observation seams, so every part
that decides *which* frames a run sees — the valid-start scan, ``max_dt_ratio``, episode
exclusions, ``episode_range``, the per-worker ``(t, k)`` RNG — is literally the same code. Given
one seed the image run therefore visits the identical ``(episode, t, goal)`` stream as the latent
run, and its proprio/action normalization comes from the same ``stats.json``: the two are directly
comparable, which is the whole point of the comparison.

Pixels come from the source HDF5 recorded in ``meta.json["source"]`` (see ``policy.h5_source`` for the
row-alignment and locality guards). Items are **uint8**: 116 MB per step at batch 128 versus 462 MB
as float32, and ``TimmObsEncoder`` divides by 255 on the GPU anyway.
"""

from __future__ import annotations

import json
from typing import Dict, Optional, Tuple

import numpy as np
from torch import Tensor
import torch

from policy.dataset import GoalConditionedLatentDataset
from policy.h5_source import (H5FrameReader, assert_not_resampled, check_alignment,
                          resolve_h5)
from policy.h5_source import require_local as assert_local_h5


class GoalConditionedImageDataset(GoalConditionedLatentDataset):
    """One preprocessed directory's episodes, served as recorded JPEG frames."""

    _OBS_KEY_CUR = "cur_images"
    _OBS_KEY_GOAL = "goal_images"

    def __init__(self, *args, require_local: bool = True, **kwargs) -> None:
        # Read before super().__init__ runs, since it calls _open_observations.
        self.require_local_h5 = bool(require_local)
        super().__init__(*args, **kwargs)

    # ── observation seams ───────────────────────────────────────────────────
    def _open_observations(self, meta: dict, in_memory: bool) -> None:
        if in_memory:
            raise ValueError(
                f"{self.path.name}: data.in_memory is not supported for image observations — "
                f"decoding {int(meta['n_frames']):,} frames x {len(self.cameras)} cameras into RAM "
                f"would need ~{3 * 224 * 224 * int(meta['n_frames']) * len(self.cameras) / 2**30:,.0f} "
                f"GiB. Set data.in_memory: false (the OS page cache over a locally staged h5 is the "
                f"intended caching layer)."
            )
        # Reject a re-strided directory before anything else: its rows do not index the h5 at all,
        # so a "stage the file first" error would be misleading.
        assert_not_resampled(meta, self.path.name)
        h5_path = assert_local_h5(resolve_h5(meta["source"]),
                                  allow_network=not self.require_local_h5)
        check_alignment(self.path, h5_path, self.cameras)
        self.h5_path = h5_path
        image_size = int(meta.get("image_size", 224))
        # The policy is built from ``latent_shape``; in image mode the shape it needs comes from the
        # vision backbone, not from the data, so leave it None and expose the pixel shape instead.
        self.latent_shape = None
        self.obs_shape: Tuple[int, int, int] = (3, image_size, image_size)
        self._reader = H5FrameReader(h5_path, self.cameras, image_size)

    def _read_frame(self, t: int) -> np.ndarray:
        return self._reader.read_one(int(t))

    def _obs_to_tensor(self, arr: np.ndarray) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr))  # uint8; /255 happens on the GPU

    def _load_norm_stats(self) -> Optional[Dict[str, list]]:
        """The directory's stats minus the DC-AE latent statistics.

        Proprio / action / ``action_delta_*`` stats are kept verbatim — identical to the latent
        run, which is what makes the two runs' losses comparable — while ``latent_mean``/``_std``
        describe stored latents and are meaningless for pixels (the model rejects them in image
        mode rather than reinterpreting them).
        """
        stats_path = self.path / "stats.json"
        if not stats_path.exists():
            return None
        with open(stats_path) as f:
            stats = json.load(f)
        # Only the state section: a directory built by data_prep/prepare_image_dataset.py has no
        # "latents" at all, and one built by preprocess_latents.py has statistics for latents this
        # policy never sees. Either way the model rejects latent stats in image mode.
        cat = lambda keys, field: [v for k in keys for v in stats["state"][k][field]]
        return {
            "proprio_mean": cat(self.proprio_keys, "mean"),
            "proprio_std": cat(self.proprio_keys, "std"),
            "action_mean": cat(self.action_keys, "mean"),
            "action_std": cat(self.action_keys, "std"),
        }
