#!/usr/bin/env python3
"""
Convert robodm ``.vla`` teleop trajectories into a single HDF5 file.

Input layout (one ``.vla`` per episode, flat under src_root):
    <src_root>/traj_<idx>.vla

Output:
    <dst_root>/<name>.h5      (name defaults to src_root's directory name)

This reuses the HDF5 writer and JPEG encoder from ``data_prep/mcap_to_hdf5.py``; the
schema is identical, so ``dataset/hdf5_jpeg_image_pair.py`` consumes the output of
all three converters. It differs from ``abc_to_mcap_hdf5.py`` in the input it takes:

  * a ``.vla`` is a robodm ``Trajectory`` — a Matroska container holding one stream
    per feature, tagged ``FEATURE_NAME``/``FEATURE_TYPE``. Camera streams are H.264,
    every other feature is a pickled Python object in a ``rawvideo`` packet;
  * ``robodm.Trajectory.add_by_dict`` writes one packet per feature per control-loop
    iteration, so *every stream is row-aligned by construction*. There is no
    per-camera clock to resample against and no inter-stream skew to reject — the
    only timeline question left is whether the loop itself stalled, which
    ``--max-gap-ms`` answers;
  * the feature set is a station config rather than a protocol constant, so cameras
    and state streams are discovered from the file instead of a hard-coded map;
  * H.264 decode + JPEG encode run in a worker pool, the parent does the writes;
  * ``--fraction`` converts a reproducible subset of the episodes.

Per-frame ``timestamps`` are nanoseconds *since the start of the episode* (``rio``'s
``Step.timestep``), not the Unix epoch the MCAP converters record — a ``.vla`` carries
no absolute clock. The ``timestamp_origin`` file attribute records which it is.
"""

from __future__ import annotations

import argparse
import datetime
import pickle
import random
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import av
import numpy as np
from tqdm import tqdm

from data_prep.mcap_utils import _nearest_index
from data_prep.mcap_to_hdf5 import _TaskWriter, _encode_jpeg, _git_sha


# ── feature naming ─────────────────────────────────────────────────────────────

TIME_FEATURE = "timestep"
INSTRUCTION_FEATURE = "instruction"
CAMERA_PREFIX = "observation/cameras/"
CAMERA_SUFFIX = "/rgb"

# Longest per-row vector kept as a state stream. Proprio and actions are a handful of
# numbers; a depth map or a LiDAR scan recorded by the same loop is thousands of them
# and belongs in neither `state/` nor this file.
MAX_STATE_DIM = 64


def camera_name(feature: str) -> Optional[str]:
    """``observation/cameras/top/rgb`` → ``top_camera``; any other feature → None."""
    if feature.startswith(CAMERA_PREFIX) and feature.endswith(CAMERA_SUFFIX):
        cam = feature[len(CAMERA_PREFIX) : -len(CAMERA_SUFFIX)]
        if cam and "/" not in cam:
            return f"{cam}_camera"
    return None


def state_name(feature: str) -> str:
    """``observation/proprio`` → ``proprio``; ``action`` → ``action``."""
    return feature.removeprefix("observation/").replace("/", "_")


def split_streams(
    container: "av.container.InputContainer",
) -> Tuple[Dict[str, str], Dict[str, object]]:
    """Split a container into (camera feature → dataset name, row feature → stream).

    robodm pickles every non-image feature into a ``rawvideo`` packet and encodes the
    images with a real video codec, so the codec — not the name — is what says how a
    stream has to be read. Streams it did not tag with a FEATURE_NAME are not features.
    """
    cameras: Dict[str, str] = {}
    rows: Dict[str, object] = {}
    for stream in container.streams:
        feature = stream.metadata.get("FEATURE_NAME")
        if not feature:
            continue
        if stream.codec_context.codec.name == "rawvideo":
            rows[feature] = stream
        elif camera_name(feature) is not None:
            cameras[feature] = camera_name(feature)
    return cameras, rows


def probe_cameras(vla_path: Path) -> List[str]:
    """Camera dataset names in this episode, in recording order. Opens, does not read."""
    with av.open(str(vla_path), mode="r", format="matroska") as container:
        return list(split_streams(container)[0].values())


# ── episode selection ──────────────────────────────────────────────────────────

def find_episodes(src_root: Path) -> List[Path]:
    """Return sorted ``*.vla`` paths directly under ``src_root``."""
    return sorted(src_root.glob("*.vla"))


def select_fraction(episodes: List[Path], fraction: float, seed: int) -> List[Path]:
    """Take a reproducible ``fraction`` of ``episodes``.

    Shuffles once with ``seed`` and keeps a prefix, so selections are nested:
    the episodes chosen at 0.1 are also chosen at 0.2. Sorted order is restored
    so the conversion writes episodes in a stable order.
    """
    if fraction >= 1.0:
        return episodes
    n = max(1, round(len(episodes) * fraction))
    shuffled = list(episodes)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:n])


# ── per-episode decoding (runs in worker processes) ────────────────────────────

def _read_row_features(
    container: "av.container.InputContainer",
    streams: Dict[str, object],
) -> Dict[str, List[object]]:
    """Depickle every non-camera stream — one packet per feature per row.

    Cheap next to the video: the payloads are a few dozen bytes each, so this pass
    only costs a read of the container.
    """
    values: Dict[str, List[object]] = {name: [] for name in streams}
    by_index = {s.index: name for name, s in streams.items()}
    for packet in container.demux(list(streams.values())):
        # PyAV ends each stream with an empty flush packet; robodm never writes a
        # zero-length payload, so both are safe to drop.
        if packet.pts is None or packet.size == 0:
            continue
        values[by_index[packet.stream.index]].append(pickle.loads(bytes(packet)))
    return values


def _encode_cameras(
    vla_path: Path,
    cam_features: Dict[str, str],
    keep_rows: np.ndarray,
    n_rows: int,
    image_size: int,
    jpeg_quality: int,
) -> Dict[str, List[bytes]]:
    """JPEG-encode the frames named by ``keep_rows`` (ascending, unique row indices).

    robodm writes one camera packet per row and records with ``tune=zerolatency``
    (no B-frames, no lookahead), so frame *i* of the decoded stream is row *i*. If a
    stream decodes to a different number of frames that mapping is unknown — and
    unknowable, since the loss could be anywhere — so this raises rather than
    guessing. Truncating instead would mislabel every frame after the loss.
    """
    wanted = np.zeros(n_rows, dtype=bool)
    wanted[keep_rows] = True

    blobs: Dict[str, List[bytes]] = {name: [] for name in cam_features.values()}
    seen: Dict[str, int] = {name: 0 for name in cam_features.values()}
    with av.open(str(vla_path), mode="r", format="matroska") as container:
        streams = {s.metadata.get("FEATURE_NAME"): s for s in container.streams}
        cam_streams = [streams[f] for f in cam_features]
        by_index = {streams[f].index: n for f, n in cam_features.items()}
        for packet in container.demux(cam_streams):
            name = by_index[packet.stream.index]
            # Decoding the trailing flush packet drains whatever the decoder buffered.
            for frame in packet.decode():
                i = seen[name]
                seen[name] += 1
                if i < n_rows and wanted[i]:
                    blobs[name].append(
                        _encode_jpeg(
                            frame.to_ndarray(format="rgb24"), image_size, jpeg_quality
                        )
                    )
    for name, n in seen.items():
        if n != n_rows:
            raise RuntimeError(
                f"camera {name!r} decoded {n} frames for {n_rows} rows; the "
                f"frame/row mapping is unrecoverable"
            )
    return blobs


def _row_timeline(
    t_ns: np.ndarray, target_hz: Optional[float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (output timestamps, row index feeding each one).

    Without ``--target-hz`` that is every row at its own (uneven) time. With it, the
    episode lands on a uniform grid spanning the same interval, each grid point taking
    the nearest row — so one dynamics step means the same wall-clock duration in every
    episode, which is what the loop's occasional stall otherwise breaks.
    """
    if target_hz is None:
        return t_ns, np.arange(len(t_ns))
    grid = np.arange(t_ns[0], t_ns[-1] + 1, round(1e9 / target_hz), dtype=np.int64)
    return grid, _nearest_index(grid, t_ns)


def _state_arrays(
    row_values: Dict[str, List[object]], keep_rows: np.ndarray
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Stack the numeric row features into ``[T, K]`` float32 arrays, skipping the big ones."""
    state: Dict[str, np.ndarray] = {}
    skipped: List[str] = []
    for feature, values in row_values.items():
        if feature in (TIME_FEATURE, INSTRUCTION_FEATURE):
            continue
        try:
            arr = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"feature {feature!r} is not a numeric stream: {exc}") from exc
        if arr.ndim == 1:  # scalar per row, e.g. gripper_position
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[1] > MAX_STATE_DIM:
            skipped.append(f"{feature} {arr.shape[1:]}")
            continue
        state[state_name(feature)] = arr[keep_rows]
    return state, skipped


def decode_episode(
    vla_path: Path,
    image_size: int,
    jpeg_quality: int,
    cameras: List[str],
    target_hz: Optional[float],
    max_gap_ns: int,
) -> Dict[str, object]:
    """Worker entry point: one ``.vla`` → JPEG blobs + per-row state arrays.

    Two passes over the container: the first depickles the row features and settles
    which rows to keep, the second decodes and JPEG-encodes only those. The first pass
    costs ~0.3 s against ~80 s of decoding, so paying for it beats encoding frames that
    ``--target-hz`` would then throw away.

    Returns a payload for ``_TaskWriter.write_episode``, or ``{"error": ...}`` so a
    single bad episode cannot kill the pool.
    """
    episode_id = vla_path.stem
    try:
        with av.open(str(vla_path), mode="r", format="matroska") as container:
            all_cameras, row_streams = split_streams(container)
            cam_features = {f: n for f, n in all_cameras.items() if n in cameras}
            missing = set(cameras) - set(cam_features.values())
            if missing:
                raise RuntimeError(f"episode has no camera stream for {sorted(missing)}")
            row_values = _read_row_features(container, row_streams)

        if TIME_FEATURE not in row_values:
            raise RuntimeError(f"episode has no {TIME_FEATURE!r} stream to build a timeline from")
        n_rows = len(row_values[TIME_FEATURE])
        ragged = {f: len(v) for f, v in row_values.items() if len(v) != n_rows}
        if ragged:
            raise RuntimeError(f"streams disagree on row count ({n_rows} rows): {ragged}")

        # Step.timestep is seconds since the episode's own start — relative, not epoch.
        # It, not the container pts, is the clock: robodm re-validates the timestamp once
        # per feature, so each row's pts is staggered +1 ms per stream and clamped upward
        # whenever the loop runs faster than one millisecond per feature.
        t_ns = np.round(np.asarray(row_values[TIME_FEATURE], dtype=np.float64) * 1e9).astype(np.int64)
        source_dt = np.diff(t_ns)
        if n_rows < 2 or source_dt.min() <= 0:
            raise RuntimeError(f"{TIME_FEATURE!r} is not strictly increasing over {n_rows} rows")
        if source_dt.max() > max_gap_ns:
            raise RuntimeError(
                f"control loop stalled for {source_dt.max()/1e6:.0f} ms "
                f"(limit {max_gap_ns/1e6:.0f} ms)"
            )

        ref_times, keep_rows = _row_timeline(t_ns, target_hz)
        if len(ref_times) < 2:
            raise RuntimeError("episode is shorter than two frames at the target rate")
        state, skipped = _state_arrays(row_values, keep_rows)

        # Encode each kept row once even when the grid lands twice on it, then fan the
        # blobs back out — --target-hz above the recording rate repeats rows.
        unique_rows, inverse = np.unique(keep_rows, return_inverse=True)
        encoded = _encode_cameras(
            vla_path, cam_features, unique_rows, n_rows, image_size, jpeg_quality
        )
        jpeg_blobs = {cam: [blobs[j] for j in inverse] for cam, blobs in encoded.items()}

        instructions = row_values.get(INSTRUCTION_FEATURE, [])
        distinct = sorted(set(instructions))
        dt = np.diff(ref_times)
        metrics = {
            "n_frames": float(len(ref_times)),
            "dt_median_ms": float(np.median(dt) / 1e6),
            "dt_max_ms": float(dt.max() / 1e6),
            "n_gaps": float((dt > 1.5 * np.median(dt)).sum()),
            "source_dt_max_ms": float(source_dt.max() / 1e6),
            # How far each grid point sits from the row that fills it. Zero without
            # --target-hz; on a grid it is the resampling error.
            "resample_ms": float(np.abs(t_ns[keep_rows] - ref_times).max() / 1e6),
        }

        warnings = []
        if len(distinct) > 1:
            warnings.append(f"instruction changes mid-episode {distinct}; keeping the first")
        if skipped:
            warnings.append(f"skipped oversized feature(s) {skipped} (> {MAX_STATE_DIM} per row)")
        return {
            "episode_id": episode_id,
            "instruction": instructions[0] if instructions else "",
            "timestamps": ref_times,
            "jpeg_blobs": jpeg_blobs,
            "state": state,
            "metrics": metrics,
            "warnings": warnings,
        }
    except Exception as exc:
        return {"episode_id": episode_id, "error": repr(exc)}


# ── conversion driver ──────────────────────────────────────────────────────────

def convert(
    episodes: List[Path],
    h5_path: Path,
    image_size: int,
    jpeg_quality: int,
    cameras: List[str],
    target_hz: Optional[float],
    max_gap_ns: int,
    workers: int,
    attrs: Dict[str, object],
) -> Tuple[int, int]:
    """Convert ``episodes`` into ``h5_path``. Returns (n_written, n_failed)."""
    decode = partial(
        decode_episode,
        image_size=image_size,
        jpeg_quality=jpeg_quality,
        cameras=cameras,
        target_hz=target_hz,
        max_gap_ns=max_gap_ns,
    )

    writer = _TaskWriter(h5_path, cameras, image_size, jpeg_quality)
    n_written = n_failed = 0
    failures: List[Tuple[str, str]] = []
    try:
        with Pool(workers) as pool, tqdm(total=len(episodes), unit="episode") as bar:
            for result in pool.imap(decode, episodes):
                bar.update(1)
                episode_id = result["episode_id"]

                if "error" in result:
                    n_failed += 1
                    failures.append((episode_id, result["error"]))
                    tqdm.write(f"  ERROR in {episode_id}: {result['error']} — skipped")
                    continue
                for warning in result["warnings"]:
                    tqdm.write(f"    warn: {episode_id}: {warning}")

                snap = writer.begin_episode()
                try:
                    writer.write_episode(
                        episode_id=episode_id,
                        instruction=result["instruction"],
                        timestamps=result["timestamps"],
                        jpeg_blobs=result["jpeg_blobs"],
                        state=result["state"],
                        metrics=result["metrics"],
                    )
                    n_written += 1
                except Exception as exc:
                    n_failed += 1
                    failures.append((episode_id, repr(exc)))
                    tqdm.write(f"  ERROR writing {episode_id}: {exc!r} — rolling back episode")
                    writer.rollback_episode(snap)
                bar.set_postfix(frames=writer.n_frames, failed=n_failed)

        writer.finalize({**attrs, "n_episodes": n_written})
    except BaseException:
        try:
            writer.f.close()
        except Exception:
            pass
        raise

    if failures:
        # Rejections are the point of the timeline checks, so surface what was dropped
        # and why — otherwise a run that silently discarded a third of its episodes
        # looks identical to a clean one.
        print(f"\nRejected {len(failures)} episode(s):")
        for episode_id, error in failures:
            print(f"  {episode_id}: {error}")
    return n_written, n_failed


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert robodm .vla teleop episodes into one HDF5 file.",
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
        default=None,
        help="Camera names to include. Default: every camera in the first episode.",
    )
    parser.add_argument(
        "--target-hz",
        type=float,
        default=None,
        help="Resample onto a uniform grid at this rate. The teleop loop free-runs and "
             "stalls occasionally, which otherwise makes one dynamics step mean "
             "different wall-clock durations within an episode. Default: keep the "
             "loop's own (uneven) timestamps.",
    )
    parser.add_argument(
        "--max-gap-ms",
        type=float,
        default=250.0,
        help="Reject an episode if the control loop ever stalled longer than this "
             "between rows. Healthy 50 Hz recordings show one ~50 ms hiccup.",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Convert this fraction of the episodes (nested across fractions).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for --fraction sampling.")
    parser.add_argument("--workers", type=int, default=8, help="Decoder worker processes.")
    parser.add_argument(
        "--name",
        default=None,
        help="Output file stem. Defaults to the src_root directory name.",
    )
    args = parser.parse_args()

    if not args.src_root.exists():
        parser.error(f"src_root does not exist: {args.src_root}")
    if not 0.0 < args.fraction <= 1.0:
        parser.error(f"--fraction must be in (0, 1], got {args.fraction}")

    all_episodes = find_episodes(args.src_root)
    if not all_episodes:
        parser.error(f"No *.vla files found under {args.src_root}")
    episodes = select_fraction(all_episodes, args.fraction, args.seed)

    available = probe_cameras(episodes[0])
    if not available:
        parser.error(f"No camera streams found in {episodes[0]}")
    if args.cameras is None:
        cameras = available
    else:
        unknown = set(args.cameras) - set(available)
        if unknown:
            parser.error(f"unknown camera(s) {sorted(unknown)}; {episodes[0].name} has {available}")
        cameras = [name for name in available if name in args.cameras]

    name = args.name or args.src_root.name
    h5_path = args.dst_root / f"{name}.h5"
    args.dst_root.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(all_episodes)} episode(s) under {args.src_root}")
    print(f"Converting {len(episodes)} ({args.fraction:g} of them, seed {args.seed})")
    print(f"Output: {h5_path}  |  image size: {args.image_size}×{args.image_size}  |  "
          f"JPEG quality: {args.quality}")
    print(f"Cameras: {cameras}  |  workers: {args.workers}")
    print(f"Target rate: {f'{args.target_hz:g} Hz' if args.target_hz else 'native (uneven)'}"
          f"  |  max loop gap: {args.max_gap_ms:g} ms")

    n_written, n_failed = convert(
        episodes=episodes,
        h5_path=h5_path,
        image_size=args.image_size,
        jpeg_quality=args.quality,
        cameras=cameras,
        target_hz=args.target_hz,
        max_gap_ns=int(args.max_gap_ms * 1e6),
        workers=args.workers,
        attrs={
            "image_size": int(args.image_size),
            "jpeg_quality": int(args.quality),
            "cameras": cameras,
            "target_hz": float(args.target_hz) if args.target_hz else 0.0,
            "max_gap_ms": float(args.max_gap_ms),
            # The MCAP converters store epoch nanoseconds here; a .vla has no absolute
            # clock, only rio's Step.timestep.
            "timestamp_origin": "episode_start",
            "created_at": datetime.datetime.now(datetime.timezone.utc)
                .isoformat(timespec="seconds"),
            "git_sha": _git_sha(),
            "source_root": str(args.src_root),
            "source_format": "vla",
            "fraction": float(args.fraction),
            "seed": int(args.seed),
        },
    )
    print(f"Wrote {n_written} episode(s) to {h5_path} ({n_failed} failed)")


if __name__ == "__main__":
    main()
