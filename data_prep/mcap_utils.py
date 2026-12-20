"""Shared helpers for reading recorded MCAP episodes (topic maps, time sync, H.264 decoding).

Used by ``data_prep/mcap_to_hdf5.py`` and ``data_prep/vla_to_hdf5.py``. (Helpers from the original
``mcap_to_jpeg.py``; its JPEG-directory export entry point is not part of this release.)
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── topic → output name mappings ──────────────────────────────────────────────

CAMERA_TOPICS: Dict[str, str] = {
    "/top-camera/image-raw":         "top_camera",
    "/left-wrist-camera/image-raw":  "left_wrist_camera",
    "/right-wrist-camera/image-raw": "right_wrist_camera",
}

STATE_TOPICS: Dict[str, str] = {
    "/left-arm-proprio":    "left_arm_proprio",
    "/right-arm-proprio":   "right_arm_proprio",
    "/left-arm-leader":     "left_arm_leader",
    "/right-arm-leader":    "right_arm_leader",
    "/left-eef-leader":     "left_eef_leader",
    "/right-eef-leader":    "right_eef_leader",
    "/left-command-state":  "left_command_state",
    "/right-command-state": "right_command_state",
}

METADATA_FILES = ("session_meta.json", "randomization.json")


# ── helpers ────────────────────────────────────────────────────────────────────

def _nearest_index(ref_times: np.ndarray, src_times: np.ndarray) -> np.ndarray:
    """Index into ``src_times`` of the sample nearest each ``ref_times`` entry.

    Both ends clamp, so a ``ref_time`` outside the range of ``src_times`` maps to the
    first/last sample however far away it is — callers must check the residual (see
    ``_nearest_sync``'s ``max_dt_ns``) rather than assume the match is close.
    """
    idx = np.searchsorted(src_times, ref_times)
    idx = np.clip(idx, 0, len(src_times) - 1)
    # Check whether the left neighbour is closer than the right
    left = np.clip(idx - 1, 0, len(src_times) - 1)
    use_left = (ref_times - src_times[left]) < (src_times[idx] - ref_times)
    return np.where(use_left, left, idx)


def _nearest_sync(
    ref_times: np.ndarray,
    src_times: np.ndarray,
    src_values: np.ndarray,
    max_dt_ns: Optional[int] = None,
) -> np.ndarray:
    """Return src_values rows nearest in time to each ref_time entry.

    A stream that starts late, dies early, or drops out mid-episode otherwise yields a
    silently held constant — a plausible-looking but fabricated command. ``max_dt_ns``
    raises instead, so the episode fails loudly rather than poisoning the dataset.
    """
    idx = _nearest_index(ref_times, src_times)
    if max_dt_ns is not None:
        resid = np.abs(src_times[idx] - ref_times)
        if resid.max() > max_dt_ns:
            raise ValueError(
                f"sync gap {resid.max()/1e6:.1f} ms exceeds {max_dt_ns/1e6:.1f} ms "
                f"({int((resid > max_dt_ns).sum())} of {len(ref_times)} frames)"
            )
    return src_values[idx]


def _h264_to_frames(nal_units: List[bytes]) -> np.ndarray:
    """Decode a list of H.264 NAL units to a uint8 numpy array [T, H, W, 3]."""
    with tempfile.TemporaryDirectory() as tmp:
        h264_path = Path(tmp) / "stream.h264"
        mp4_path  = Path(tmp) / "stream.mp4"

        with open(h264_path, "wb") as fh:
            for nal in nal_units:
                fh.write(nal)

        subprocess.run(
            ["ffmpeg", "-y", "-f", "h264", "-i", str(h264_path),
             "-c:v", "copy", str(mp4_path)],
            check=True,
            capture_output=True,
        )

        import decord  # optional dependency (`uv sync --extra data-prep`), only needed here

        vr = decord.VideoReader(str(mp4_path))
        return vr.get_batch(list(range(len(vr)))).asnumpy()


def find_episodes(src_root: Path) -> List[Tuple[Path, Path]]:
    """Return (mcap_path, relative_episode_path) pairs under src_root."""
    episodes = []
    for mcap in sorted(src_root.rglob("output.mcap")):
        rel = mcap.parent.relative_to(src_root)
        episodes.append((mcap, rel))
    return episodes
