#!/usr/bin/env python3
"""
Convert MCAP robot demonstrations to a single HDF5 file per task.

Input layout:
    <src_root>/<task_name>/episode_<uuid>/output.mcap

Output layout:
    <dst_root>/<task_name>.h5
    <dst_root>/<task_name>/<episode_id>.session_meta.json   (sidecar, if present)
    <dst_root>/<task_name>/<episode_id>.randomization.json  (sidecar, if present)

The .h5 file packs resized JPEG-encoded frames for every camera, robot state
arrays, episode metadata, and per-frame timestamps. See
``dataset/hdf5_jpeg_image_pair.py`` for the consumer-side schema.
"""

from __future__ import annotations

import argparse
import datetime
import shutil
import subprocess
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Allow `python data_prep/mcap_to_hdf5.py ...` (direct invocation) in addition
# to `python -m data_prep.mcap_to_hdf5 ...` by putting the project root on path.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm

from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory

from data_prep.mcap_utils import (
    CAMERA_TOPICS,
    METADATA_FILES,
    STATE_TOPICS,
    _h264_to_frames,
    _nearest_sync,
    find_episodes,
)


# ── helpers ────────────────────────────────────────────────────────────────────

def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parent,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return ""


def _encode_jpeg(frame: np.ndarray, image_size: int, quality: int) -> bytes:
    img = Image.fromarray(frame)
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BICUBIC)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _read_episode(
    mcap_path: Path,
    active_camera_topics: Dict[str, str],
) -> Tuple[
    Dict[str, List[bytes]],
    Dict[str, List[int]],
    Dict[str, List[List[float]]],
    Dict[str, List[int]],
    Optional[str],
]:
    camera_nals: Dict[str, List[bytes]] = {t: [] for t in active_camera_topics}
    camera_times: Dict[str, List[int]] = {t: [] for t in active_camera_topics}
    state_values: Dict[str, List[List[float]]] = {t: [] for t in STATE_TOPICS}
    state_times: Dict[str, List[int]] = {t: [] for t in STATE_TOPICS}
    instruction: Optional[str] = None

    with open(mcap_path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, channel, message, proto_msg in reader.iter_decoded_messages():
            topic = channel.topic
            if topic in active_camera_topics:
                camera_nals[topic].append(bytes(proto_msg.data))
                camera_times[topic].append(message.log_time)
            elif topic in STATE_TOPICS:
                state_values[topic].append(list(proto_msg.position))
                state_times[topic].append(message.log_time)
            elif topic == "/instruction":
                instruction = proto_msg.data
    return camera_nals, camera_times, state_values, state_times, instruction


# ── HDF5 writer ────────────────────────────────────────────────────────────────

class _TaskWriter:
    """Append-as-you-go writer for one task's HDF5 file."""

    JPEG_DTYPE = h5py.vlen_dtype(np.uint8)
    STR_DTYPE = h5py.string_dtype(encoding="utf-8")

    def __init__(
        self,
        path: Path,
        cameras: List[str],
        image_size: int,
        jpeg_quality: int,
    ) -> None:
        self.path = path
        self.cameras = list(cameras)
        self.image_size = image_size
        self.jpeg_quality = jpeg_quality
        self.f = h5py.File(path, "w")

        # Per-episode bookkeeping (1 row per episode).
        self.f.create_dataset("ep_len", shape=(0,), maxshape=(None,), dtype=np.int64)
        self.f.create_dataset("ep_offset", shape=(0,), maxshape=(None,), dtype=np.int64)
        self.f.create_dataset(
            "episode_ids", shape=(0,), maxshape=(None,), dtype=self.STR_DTYPE
        )
        self.f.create_dataset(
            "instructions", shape=(0,), maxshape=(None,), dtype=self.STR_DTYPE
        )

        # Per-frame reference-camera timestamps.
        self.f.create_dataset(
            "timestamps",
            shape=(0,),
            maxshape=(None,),
            dtype=np.int64,
            chunks=(256,),
        )

        # Vlen JPEG blob per camera. chunks=(256,) keeps per-sample reads cheap
        # (a chunk holds 256 (length, heap_id) pairs ≈ 4 KB of metadata, aligned
        # with the OS page size; the actual JPEG bytes live in global heap
        # collections independent of chunk size) while making `ds[:]` bulk loads
        # ~256× faster than chunks=(1,) — critical for `in_memory=True` over NFS.
        cam_group = self.f.create_group("cameras")
        for cam in self.cameras:
            cam_group.create_dataset(
                cam,
                shape=(0,),
                maxshape=(None,),
                dtype=self.JPEG_DTYPE,
                chunks=(256,),
            )

        # State datasets are created on first sight (we infer K from the data).
        self.f.create_group("state")
        self._state_dims: Dict[str, int] = {}

        # Per-episode alignment diagnostics (one scalar per episode per name), so a
        # consumer can filter on sync quality without re-reading the MCAPs. Created on
        # first sight and NaN-filled for episodes that did not report them — NaN rather
        # than 0.0, since "no measurement" must not read as "perfectly aligned".
        self.f.create_group("metrics")
        self._metric_names: List[str] = []

        self.n_frames: int = 0

    # ── append / rollback ────────────────────────────────────────────────

    def _ensure_state_dataset(self, name: str, dim: int) -> None:
        if name in self._state_dims:
            if self._state_dims[name] != dim:
                raise ValueError(
                    f"state {name!r} dim changed from {self._state_dims[name]} to {dim}"
                )
            return
        chunk_rows = 256
        ds = self.f["state"].create_dataset(
            name,
            shape=(0, dim),
            maxshape=(None, dim),
            dtype=np.float32,
            chunks=(chunk_rows, dim),
        )
        if self.n_frames > 0:
            # Pad with HDF5 fill (zero) so this stream lines up with timestamps.
            ds.resize((self.n_frames, dim))
        self._state_dims[name] = dim

    def _ensure_metric_dataset(self, name: str) -> None:
        if name in self._metric_names:
            return
        ds = self.f["metrics"].create_dataset(
            name, shape=(0,), maxshape=(None,), dtype=np.float64, fillvalue=np.nan
        )
        n_ep = self.f["ep_len"].shape[0]
        if n_ep > 0:
            ds.resize((n_ep,))  # NaN-fill the episodes written before this metric existed
        self._metric_names.append(name)

    def begin_episode(self) -> Dict[str, int]:
        """Snapshot pre-episode sizes so we can roll back on a per-episode error."""
        snap = {
            "ep_len": self.f["ep_len"].shape[0],
            "ep_offset": self.f["ep_offset"].shape[0],
            "episode_ids": self.f["episode_ids"].shape[0],
            "instructions": self.f["instructions"].shape[0],
            "timestamps": self.f["timestamps"].shape[0],
            "n_frames": self.n_frames,
        }
        for cam in self.cameras:
            snap[f"cam:{cam}"] = self.f[f"cameras/{cam}"].shape[0]
        for name in self._state_dims:
            snap[f"state:{name}"] = self.f[f"state/{name}"].shape[0]
        for name in self._metric_names:
            snap[f"metric:{name}"] = self.f[f"metrics/{name}"].shape[0]
        return snap

    def rollback_episode(self, snap: Dict[str, int]) -> None:
        for key in ("ep_len", "ep_offset", "episode_ids", "instructions", "timestamps"):
            self.f[key].resize((snap[key],))
        for cam in self.cameras:
            self.f[f"cameras/{cam}"].resize((snap[f"cam:{cam}"],))
        # A stream first seen in the *failing* episode is absent from `snap`, so fall
        # back to the pre-episode row count. Without this the rollback raises KeyError
        # from inside the exception handler and kills the whole run.
        for name, dim in self._state_dims.items():
            self.f[f"state/{name}"].resize((snap.get(f"state:{name}", snap["n_frames"]), dim))
        for name in self._metric_names:
            self.f[f"metrics/{name}"].resize((snap.get(f"metric:{name}", snap["ep_len"]),))
        self.n_frames = snap["n_frames"]

    def write_episode(
        self,
        episode_id: str,
        instruction: str,
        timestamps: np.ndarray,
        jpeg_blobs: Dict[str, List[bytes]],
        state: Dict[str, np.ndarray],
        metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        T = int(timestamps.shape[0])
        if T <= 0:
            raise ValueError("episode has zero frames after truncation")
        for cam, blobs in jpeg_blobs.items():
            if len(blobs) != T:
                raise ValueError(f"camera {cam!r}: {len(blobs)} blobs vs {T} timestamps")
        for name, arr in state.items():
            if arr.shape[0] != T:
                raise ValueError(f"state {name!r}: {arr.shape[0]} rows vs {T} timestamps")
            self._ensure_state_dataset(name, arr.shape[1])

        offset = self.n_frames
        new_n = offset + T

        # Timestamps.
        self.f["timestamps"].resize((new_n,))
        self.f["timestamps"][offset:new_n] = timestamps

        # Cameras (vlen JPEG bytes).
        for cam in self.cameras:
            ds = self.f[f"cameras/{cam}"]
            ds.resize((new_n,))
            arr = np.empty(T, dtype=object)
            for i, b in enumerate(jpeg_blobs[cam]):
                arr[i] = np.frombuffer(b, dtype=np.uint8)
            ds[offset:new_n] = arr

        # State streams: extend every known dataset to new_n so they stay aligned
        # with `timestamps`. Streams missing this episode are zero-filled.
        for name, dim in self._state_dims.items():
            ds = self.f[f"state/{name}"]
            ds.resize((new_n, dim))
            if name in state:
                ds[offset:new_n] = state[name]

        # Per-episode metadata (write last so partial-episode rollback is simpler).
        ep_idx = self.f["ep_len"].shape[0]
        self.f["ep_len"].resize((ep_idx + 1,))
        self.f["ep_offset"].resize((ep_idx + 1,))
        self.f["episode_ids"].resize((ep_idx + 1,))
        self.f["instructions"].resize((ep_idx + 1,))

        self.f["ep_len"][ep_idx] = T
        self.f["ep_offset"][ep_idx] = offset
        self.f["episode_ids"][ep_idx] = episode_id
        self.f["instructions"][ep_idx] = instruction or ""

        for name in metrics or {}:
            self._ensure_metric_dataset(name)
        for name in self._metric_names:
            ds = self.f[f"metrics/{name}"]
            ds.resize((ep_idx + 1,))
            ds[ep_idx] = (metrics or {}).get(name, np.nan)

        self.n_frames = new_n

    def finalize(self, attrs: Dict[str, object]) -> None:
        for k, v in attrs.items():
            self.f.attrs[k] = v
        self.f.close()


# ── per-task conversion ────────────────────────────────────────────────────────

def convert_task(
    task: str,
    episodes: List[Tuple[Path, Path]],
    dst_root: Path,
    image_size: int,
    jpeg_quality: int,
    cameras: List[str],
    skip_existing: bool,
) -> None:
    h5_path = dst_root / f"{task}.h5"
    if skip_existing and h5_path.exists():
        tqdm.write(f"  skip task (exists): {task}")
        return

    h5_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_dir = dst_root / task
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    active_camera_topics = {
        topic: name for topic, name in CAMERA_TOPICS.items() if name in cameras
    }
    if not active_camera_topics:
        raise ValueError(f"No active camera topics — requested cameras={cameras}")

    writer = _TaskWriter(h5_path, cameras, image_size, jpeg_quality)
    try:
        for mcap_path, rel_path in tqdm(episodes, unit="episode", desc=task, leave=False):
            episode_id = rel_path.name
            snap = writer.begin_episode()
            try:
                _convert_one_episode(
                    mcap_path=mcap_path,
                    episode_id=episode_id,
                    writer=writer,
                    image_size=image_size,
                    jpeg_quality=jpeg_quality,
                    active_camera_topics=active_camera_topics,
                    sidecar_dir=sidecar_dir,
                )
            except Exception as exc:
                tqdm.write(f"    ERROR in {rel_path}: {exc!r} — rolling back episode")
                writer.rollback_episode(snap)

        writer.finalize(
            {
                "image_size": int(image_size),
                "jpeg_quality": int(jpeg_quality),
                "cameras": cameras,
                "created_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "git_sha": _git_sha(),
            }
        )
    except BaseException:
        try:
            writer.f.close()
        except Exception:
            pass
        raise


def _convert_one_episode(
    mcap_path: Path,
    episode_id: str,
    writer: _TaskWriter,
    image_size: int,
    jpeg_quality: int,
    active_camera_topics: Dict[str, str],
    sidecar_dir: Path,
) -> None:
    camera_nals, camera_times, state_values, state_times, instruction = _read_episode(
        mcap_path, active_camera_topics
    )

    ref_topic = next((t for t in active_camera_topics if camera_nals[t]), None)
    if ref_topic is None:
        raise RuntimeError(f"No camera frames found in {mcap_path}")

    ref_times_full = np.array(camera_times[ref_topic], dtype=np.int64)

    jpeg_blobs: Dict[str, List[bytes]] = {}
    frame_counts: List[int] = []
    for topic, cam_name in active_camera_topics.items():
        nals = camera_nals[topic]
        if not nals:
            raise RuntimeError(f"Camera {cam_name!r} has no frames in {mcap_path}")
        frames = _h264_to_frames(nals)
        jpeg_blobs[cam_name] = [_encode_jpeg(f, image_size, jpeg_quality) for f in frames]
        frame_counts.append(len(frames))

    T_ep = min(frame_counts + [len(ref_times_full)])
    if any(c != T_ep for c in frame_counts) or len(ref_times_full) != T_ep:
        tqdm.write(
            f"    warn: {episode_id}: length mismatch "
            f"(ref={len(ref_times_full)}, cams={frame_counts}); truncating to {T_ep}"
        )
    ref_times = ref_times_full[:T_ep]
    for cam in jpeg_blobs:
        jpeg_blobs[cam] = jpeg_blobs[cam][:T_ep]

    state_synced: Dict[str, np.ndarray] = {}
    for topic, arr_name in STATE_TOPICS.items():
        vals = state_values[topic]
        times = state_times[topic]
        if not vals:
            continue
        src_arr = np.array(vals, dtype=np.float32)
        src_times = np.array(times, dtype=np.int64)
        state_synced[arr_name] = _nearest_sync(ref_times, src_times, src_arr)

    writer.write_episode(
        episode_id=episode_id,
        instruction=instruction or "",
        timestamps=ref_times,
        jpeg_blobs=jpeg_blobs,
        state=state_synced,
    )

    src_dir = mcap_path.parent
    for fname in METADATA_FILES:
        src = src_dir / fname
        if src.exists():
            shutil.copy2(src, sidecar_dir / f"{episode_id}.{fname}")


# ── main ───────────────────────────────────────────────────────────────────────

def _group_by_task(
    episodes: List[Tuple[Path, Path]],
) -> Dict[str, List[Tuple[Path, Path]]]:
    by_task: Dict[str, List[Tuple[Path, Path]]] = defaultdict(list)
    for mcap_path, rel in episodes:
        task = rel.parts[0] if len(rel.parts) >= 2 else "_root"
        by_task[task].append((mcap_path, rel))
    return by_task


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert MCAP robot demos into one HDF5 file per task.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("src_root", type=Path)
    parser.add_argument("dst_root", type=Path)
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (1–95).")
    parser.add_argument(
        "--image-size",
        type=int,
        required=True,
        help="Resize frames to PX×PX before JPEG-encoding and packing.",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=list(CAMERA_TOPICS.values()),
        help="Camera names to include.",
    )
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if not args.src_root.exists():
        parser.error(f"src_root does not exist: {args.src_root}")

    episodes = find_episodes(args.src_root)
    if not episodes:
        parser.error(f"No output.mcap files found under {args.src_root}")

    by_task = _group_by_task(episodes)
    print(
        f"Found {len(episodes)} episode(s) across {len(by_task)} task(s) "
        f"under {args.src_root}"
    )
    print(
        f"Output root: {args.dst_root}  |  "
        f"image size: {args.image_size}×{args.image_size}  |  "
        f"JPEG quality: {args.quality}"
    )
    print(f"Cameras: {args.cameras}")

    args.dst_root.mkdir(parents=True, exist_ok=True)
    for task, ep_list in by_task.items():
        tqdm.write(f"converting task: {task} ({len(ep_list)} episodes)")
        convert_task(
            task=task,
            episodes=ep_list,
            dst_root=args.dst_root,
            image_size=args.image_size,
            jpeg_quality=args.quality,
            cameras=args.cameras,
            skip_existing=args.skip_existing,
        )


if __name__ == "__main__":
    main()
