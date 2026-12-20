"""Re-render sim camera images in recorded (delivered) teleop episodes to exactly match sim states.

During recording, XdofSimNode rendered camera frames in a background loop at an irregular
(and lagging) cadence, so the delivered camera images neither align with nor exactly depict
the recorded sim states.  This script rebuilds each episode's camera streams by:

  1. Recompiling the exact recording-time MuJoCo scene from ``scene_assembled.xml``
     (mug variant, scale, tray pose/color are all baked in by ``mj_saveLastXML``;
     only the recording machine's absolute asset paths are rewritten to local ones).
  2. Rendering one frame per sim state in ``sim_state.mcap`` (full qpos timeline) with the
     same sRGB gamma LUT the recorder applied.
  3. Re-encoding H.264 and rewriting ``output.mcap`` with the camera messages replaced.
     New camera timestamps equal the sim-state timestamps exactly (rebased to the
     episode-relative timeline used by the customer conversion, recovered by pairing
     sim states 1:1 with the proprio messages).  All non-camera messages pass through
     byte-identical.  ``timestamp.npy`` (absolute per-camera-frame wall-clock seconds) is
     regenerated onto the new timeline only when the source had one -- or for every
     episode, if ``--force-timestamp-npy`` is given.  Every other file is copied
     unmodified, so the output file set mirrors the input exactly unless that flag is set.

The epoch is recovered by cross-checking every per-step state topic (proprio + command,
left + right); an episode where one such topic carries a single extra boundary message
(sim states one short) is still handled, since the true 1:1 pairing is the run whose
``sim - state`` difference is bit-constant.

Usage (from the repository root):
    MUJOCO_GL=egl python -m data_prep.rerender_sim_cameras \
        /path/to/delivered_data /path/to/output [--workers 4]

Requirements: mujoco, av (PyAV), mcap, mcap-protobuf-support, numpy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

# Must be set before mujoco is imported.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import av
import mujoco
import numpy as np
from mcap.reader import make_reader
from mcap.records import Channel, Schema
from mcap.writer import CompressionType
from mcap.writer import Writer as McapWriter
from mcap_protobuf.decoder import DecoderFactory

logger = logging.getLogger("rerender_sim_cameras")

# Same gamma LUT the recorder applied to rendered frames before writing
# (the recorder's _SRGB_LUT).
_SRGB_LUT = np.uint8((np.linspace(0.0, 1.0, 256) ** (1.0 / 2.2)) * 255.0 + 0.5)

_CAMERA_SCHEMA_NAME = "foxglove.CompressedVideo"
_ASSETS_PATH_RE = re.compile(r'(?<=")/[^"]*?/xdof_sim/models/assets/')
_DEFAULT_ASSETS_DIR = Path(__file__).resolve().parents[1] / "xdof_sim" / "models" / "assets"
_PIXEL_CHECK_WARN_THRESHOLD = 20.0  # mean abs uint8 diff vs original recording


@dataclass
class Config:
    input_root: Path
    output_root: Path
    assets_dir: Path
    crf: int = 18
    preset: str = "medium"
    gop: int = 60
    pixel_check: bool = True
    overwrite: bool = False
    force_timestamp_npy: bool = False


@dataclass
class CameraStream:
    topic: str
    channel_id: int
    frame_id: str
    msg_class: type  # dynamic protobuf class built from the file's own schema
    width: int
    height: int
    cam_name: str  # MuJoCo camera name
    orig_log_times: np.ndarray  # (T,) int64 episode-relative ns
    orig_blobs: list[bytes]  # original Annex-B frame payloads (for pixel check)


@dataclass
class EpisodeData:
    profile: str
    schemas: dict[int, Schema]
    channels: dict[int, Channel]
    # Non-camera messages, byte-identical passthrough: (channel_id, log_time, publish_time, sequence, data)
    passthrough: list[tuple[int, int, int, int, bytes]]
    cameras: dict[str, CameraStream]


# ---------------------------------------------------------------------------
# Episode loading
# ---------------------------------------------------------------------------


def find_episodes(input_root: Path) -> list[Path]:
    """Episode dirs are those containing sim_state.mcap (validated further per episode)."""
    return sorted({p.parent for p in input_root.rglob("sim_state.mcap")})


def load_sim_states(episode_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load (log_times_ns int64 (N,), qpos float64 (N, nq)) from sim_state.mcap."""
    log_times: list[int] = []
    qposes: list[list[float]] = []
    with open(episode_dir / "sim_state.mcap", "rb") as f:
        for _schema, _channel, message in make_reader(f).iter_messages():
            log_times.append(message.log_time)
            qposes.append(json.loads(message.data)["qpos"])
    if not log_times:
        raise ValueError("sim_state.mcap contains no messages")
    lt = np.array(log_times, dtype=np.int64)
    if np.any(np.diff(lt) < 0):
        raise ValueError("sim_state.mcap log_times are not sorted")
    return lt, np.array(qposes, dtype=np.float64)


def read_output_mcap(path: Path) -> EpisodeData:
    """Read output.mcap, splitting camera channels from byte-identical passthrough messages."""
    decoder_factory = DecoderFactory()
    schemas: dict[int, Schema] = {}
    channels: dict[int, Channel] = {}
    passthrough: list[tuple[int, int, int, int, bytes]] = []
    cameras: dict[str, CameraStream] = {}
    cam_blobs: dict[int, list[tuple[int, bytes]]] = {}  # channel_id -> [(log_time, raw_proto_bytes)]

    with open(path, "rb") as f:
        reader = make_reader(f)
        profile = reader.get_header().profile
        for schema, channel, message in reader.iter_messages():
            if schema.id not in schemas:
                schemas[schema.id] = schema
            if channel.id not in channels:
                channels[channel.id] = channel
            if schema.name == _CAMERA_SCHEMA_NAME:
                cam_blobs.setdefault(channel.id, []).append((message.log_time, message.data))
            else:
                passthrough.append(
                    (channel.id, message.log_time, message.publish_time, message.sequence, message.data)
                )

    for channel_id, entries in cam_blobs.items():
        channel = channels[channel_id]
        schema = schemas[channel.schema_id]
        decoder = decoder_factory.decoder_for(channel.message_encoding, schema)
        if decoder is None:
            raise ValueError(f"No protobuf decoder for camera channel {channel.topic}")
        entries.sort(key=lambda e: e[0])
        first = decoder(entries[0][1])
        if first.format != "h264":
            raise ValueError(f"{channel.topic}: unsupported video format {first.format!r}")
        height, width = _decode_first_frame_shape(bytes(first.data))
        cameras[channel.topic] = CameraStream(
            topic=channel.topic,
            channel_id=channel_id,
            frame_id=first.frame_id,
            msg_class=type(first),
            width=width,
            height=height,
            cam_name=_camera_name_from_frame_id(first.frame_id),
            orig_log_times=np.array([e[0] for e in entries], dtype=np.int64),
            orig_blobs=[bytes(decoder(data).data) for _, data in entries],
        )

    if not cameras:
        raise ValueError("output.mcap contains no foxglove.CompressedVideo channels")
    return EpisodeData(profile=profile, schemas=schemas, channels=channels, passthrough=passthrough, cameras=cameras)


def _camera_name_from_frame_id(frame_id: str) -> str:
    """Map a recorded frame_id to its MuJoCo camera name.

    The recorder saved files as ``{cam_name}_camera-images-rgb`` (e.g. ``left_camera-images-rgb``
    for MuJoCo camera ``left``), and the conversion used that stem as frame_id.
    """
    stem = frame_id.removesuffix("-images-rgb")
    if stem == frame_id:
        raise ValueError(f"Unexpected camera frame_id {frame_id!r}")
    cam_name = stem.removesuffix("_camera")
    if cam_name == stem:
        raise ValueError(f"Unexpected camera frame_id {frame_id!r}")
    return cam_name


def _decode_first_frame_shape(blob: bytes) -> tuple[int, int]:
    """Decode one Annex-B keyframe payload to get (height, width)."""
    codec = av.CodecContext.create("h264", "r")
    for frame in [*codec.decode(av.Packet(blob)), *codec.decode(None)]:
        return frame.height, frame.width
    raise ValueError("Could not decode first camera frame")


# ---------------------------------------------------------------------------
# Timestamp recovery
# ---------------------------------------------------------------------------


def _epoch_from_topic(topic_times: np.ndarray, sim_log_times: np.ndarray) -> int | None:
    """Return the rebasing epoch implied by one per-step topic, or None if it doesn't pair.

    XdofSimNode wrote each proprio/command message and the sim_state qpos message with the
    *same* ``time.time()`` per control step, so a correct 1:1 pairing yields a bit-constant
    ``sim_log_time - rebased_log_time`` across every step.  A misaligned pairing instead
    inherits the ~34 ms inter-step jitter, so a zero-spread difference is an unambiguous
    signature of the true alignment.

    Some episodes carry one extra state message (a step whose proprio/command write landed
    but whose sim_state write didn't — observed at an episode boundary).  When the topic is
    exactly one longer than the sim timeline, the true pairing is whichever contiguous run
    (drop the first message, or drop the last) reproduces the zero-spread signature.
    """
    n_sim = len(sim_log_times)
    if len(topic_times) == n_sim:
        candidates = [topic_times]
    elif len(topic_times) == n_sim + 1:
        candidates = [topic_times[1:], topic_times[:-1]]  # extra at start, or extra at end
    else:
        return None

    matches = {
        int((sim_log_times - cand)[0])
        for cand in candidates
        if (sim_log_times - cand).min() == (sim_log_times - cand).max()
    }
    return matches.pop() if len(matches) == 1 else None  # None if no match or ambiguous


def recover_epoch_ns(episode: EpisodeData, sim_log_times: np.ndarray) -> int:
    """Recover the rebasing epoch by pairing sim states with same-step state messages.

    Cross-checks every per-step passthrough topic (proprio + command, left + right) and
    requires them to agree, so a single topic's off-by-one can never skew the result.
    """
    by_topic: dict[str, list[int]] = {}
    for channel_id, log_time, _pub, _seq, _data in episode.passthrough:
        by_topic.setdefault(episode.channels[channel_id].topic, []).append(log_time)

    epochs: dict[str, int] = {}
    for topic, log_times in by_topic.items():
        epoch = _epoch_from_topic(np.array(sorted(log_times), dtype=np.int64), sim_log_times)
        if epoch is not None:
            epochs[topic] = epoch
    if not epochs:
        raise ValueError(
            f"Could not recover epoch: no passthrough topic pairs 1:1 with the {len(sim_log_times)} sim states"
        )
    if len(set(epochs.values())) != 1:
        raise ValueError(f"Inconsistent epoch candidates across topics: {epochs}")
    return next(iter(epochs.values()))


def compute_camera_log_times(sim_log_times: np.ndarray, epoch_ns: int) -> np.ndarray:
    """Rebase sim-state times onto the episode-relative timeline, enforcing strict monotonicity."""
    cam_lt = sim_log_times - epoch_ns
    if cam_lt[0] < 0:
        raise ValueError(f"First sim state precedes the episode epoch (rebased ts {cam_lt[0]} ns)")
    bumps = 0
    for i in range(1, len(cam_lt)):
        if cam_lt[i] <= cam_lt[i - 1]:
            # Same 1 µs bump the original conversion applied to duplicate capture timestamps.
            cam_lt[i] = cam_lt[i - 1] + 1000
            bumps += 1
    if bumps:
        logger.warning("Bumped %d duplicate camera timestamps by 1 µs", bumps)
    return cam_lt


# ---------------------------------------------------------------------------
# Scene + rendering
# ---------------------------------------------------------------------------


def load_model(episode_dir: Path, assets_dir: Path) -> mujoco.MjModel:
    """Compile scene_assembled.xml with the recording machine's asset paths rewritten to local ones."""
    xml = (episode_dir / "scene_assembled.xml").read_text()
    xml = _ASSETS_PATH_RE.sub(str(assets_dir) + "/", xml)
    return mujoco.MjModel.from_xml_string(xml)


def render_episode_frames(
    model: mujoco.MjModel,
    qposes: np.ndarray,
    cameras: list[CameraStream],
    rel_times_s: np.ndarray,
    cfg: Config,
) -> dict[str, list[tuple[bool, bytes]]]:
    """Render every sim state for every camera and H.264-encode.

    Returns {topic: [(is_keyframe, annexb_bytes), ...]} with exactly one packet per sim state,
    in sim-state order (B-frames are disabled so decode order == presentation order).
    """
    for cam in cameras:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam.cam_name)
        if cam_id < 0:
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
            raise ValueError(f"Camera {cam.cam_name!r} (topic {cam.topic}) not in model cameras {names}")

    data = mujoco.MjData(model)
    renderers: dict[tuple[int, int], mujoco.Renderer] = {}
    for cam in cameras:
        key = (cam.height, cam.width)
        if key not in renderers:
            renderers[key] = mujoco.Renderer(model, height=cam.height, width=cam.width)

    median_dt = float(np.median(np.diff(rel_times_s))) if len(rel_times_s) > 1 else 1.0 / 30.0
    fps = max(1, round(1.0 / median_dt))

    results: dict[str, list[tuple[bool, bytes]]] = {}
    with tempfile.TemporaryDirectory(prefix="rerender_") as tmp_dir:
        encoders = {
            cam.topic: _CamEncoder(Path(tmp_dir) / f"{cam.cam_name}.mp4", cam.width, cam.height, fps, cfg)
            for cam in cameras
        }
        try:
            for i in range(len(qposes)):
                data.qpos[:] = qposes[i]
                mujoco.mj_forward(model, data)
                for cam in cameras:
                    renderer = renderers[(cam.height, cam.width)]
                    renderer.update_scene(data, camera=cam.cam_name)
                    encoders[cam.topic].add(_SRGB_LUT[renderer.render()], i)
                if (i + 1) % 1000 == 0:
                    logger.info("  rendered %d/%d states", i + 1, len(qposes))
        finally:
            for renderer in renderers.values():
                renderer.close()
        for cam in cameras:
            encoders[cam.topic].close()
            packets = _mp4_to_annexb_packets(encoders[cam.topic].path)
            if len(packets) != len(qposes):
                raise RuntimeError(f"{cam.topic}: encoded {len(packets)} packets for {len(qposes)} frames")
            if not packets[0][0]:
                raise RuntimeError(f"{cam.topic}: first packet is not a keyframe")
            results[cam.topic] = packets
    return results


class _CamEncoder:
    """H.264 MP4 encoder producing exactly one in-order packet per frame (no B-frames)."""

    def __init__(self, path: Path, width: int, height: int, fps: int, cfg: Config):
        self.path = path
        self._container = av.open(str(path), "w", format="mp4")
        self._stream = self._container.add_stream(
            "libx264",
            rate=fps,
            options={"crf": str(cfg.crf), "preset": cfg.preset, "g": str(cfg.gop), "bf": "0"},
        )
        self._stream.width = width
        self._stream.height = height
        self._stream.pix_fmt = "yuv420p"
        self._stream.codec_context.time_base = Fraction(1, fps)

    def add(self, img: np.ndarray, index: int) -> None:
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        frame.pts = index
        for packet in self._stream.encode(frame):
            self._container.mux(packet)

    def close(self) -> None:
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()


def _avcc_extradata_to_annexb(extradata: bytes) -> bytes:
    """Unwrap avcC SPS/PPS NALUs and prefix each with an Annex-B start code (mirrors keystone)."""
    if not extradata or len(extradata) < 7:
        return b""
    nalus = []
    offset = 5
    for count_mask in (0x1F, 0xFF):  # SPS count (5 bits), then PPS count (full byte)
        if offset >= len(extradata):
            break
        count = extradata[offset] & count_mask
        offset += 1
        for _ in range(count):
            size = int.from_bytes(extradata[offset : offset + 2], "big")
            offset += 2
            nalus.append(b"\x00\x00\x00\x01" + extradata[offset : offset + size])
            offset += size
    return b"".join(nalus)


def _avcc_packet_to_annexb(packet_bytes: bytes) -> bytes:
    """Replace 4-byte AVCC NALU length prefixes with Annex-B start codes (mirrors keystone)."""
    i = 0
    out = bytearray()
    while i + 4 <= len(packet_bytes):
        size = int.from_bytes(packet_bytes[i : i + 4], "big")
        i += 4
        out += b"\x00\x00\x00\x01" + packet_bytes[i : i + size]
        i += size
    return bytes(out)


def _mp4_to_annexb_packets(path: Path) -> list[tuple[bool, bytes]]:
    """Demux an MP4 into per-frame Annex-B payloads, SPS/PPS prepended to keyframes."""
    container = av.open(str(path))
    stream = container.streams.video[0]
    header = _avcc_extradata_to_annexb(stream.codec_context.extradata or b"")
    packets: list[tuple[bool, bytes]] = []
    for packet in container.demux(stream):
        if packet.pts is None or packet.dts is None:
            continue  # flush packet
        payload = _avcc_packet_to_annexb(bytes(packet))
        if packet.is_keyframe and header:
            payload = header + payload
        packets.append((bool(packet.is_keyframe), payload))
    container.close()
    return packets


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------


def write_output_mcap(
    out_path: Path,
    episode: EpisodeData,
    camera_packets: dict[str, list[tuple[bool, bytes]]],
    cam_log_times: np.ndarray,
) -> None:
    """Write the new output.mcap: passthrough messages unchanged + re-rendered camera messages."""
    new_camera_msgs: list[tuple[int, int, int, int, bytes]] = []
    for topic, packets in camera_packets.items():
        cam = episode.cameras[topic]
        for i, (_is_key, payload) in enumerate(packets):
            log_time = int(cam_log_times[i])
            msg = cam.msg_class()
            msg.timestamp.FromNanoseconds(log_time)
            msg.frame_id = cam.frame_id
            msg.format = "h264"
            msg.data = payload
            new_camera_msgs.append((cam.channel_id, log_time, log_time, 0, msg.SerializeToString()))

    merged = episode.passthrough + new_camera_msgs
    merged.sort(key=lambda m: m[1])  # stable: ties keep passthrough-before-camera order

    with open(out_path, "wb") as f:
        writer = McapWriter(f, compression=CompressionType.ZSTD)
        writer.start(profile=episode.profile, library="market42 rerender_sim_cameras")
        schema_id_map = {
            old_id: writer.register_schema(name=s.name, encoding=s.encoding, data=s.data)
            for old_id, s in sorted(episode.schemas.items())
        }
        channel_id_map = {
            old_id: writer.register_channel(
                topic=c.topic,
                message_encoding=c.message_encoding,
                schema_id=schema_id_map[c.schema_id],
                metadata=c.metadata,
            )
            for old_id, c in sorted(episode.channels.items())
        }
        for channel_id, log_time, publish_time, sequence, data in merged:
            writer.add_message(
                channel_id=channel_id_map[channel_id],
                log_time=log_time,
                data=data,
                publish_time=publish_time,
                sequence=sequence,
            )
        writer.finish()


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _passthrough_digests(path: Path) -> dict[str, tuple[int, str]]:
    """Per-topic (count, sha256) over sorted non-camera messages for byte-identity comparison."""
    by_topic: dict[str, list[tuple[int, int, bytes]]] = {}
    with open(path, "rb") as f:
        for schema, channel, message in make_reader(f).iter_messages():
            if schema.name == _CAMERA_SCHEMA_NAME:
                continue
            by_topic.setdefault(channel.topic, []).append((message.log_time, message.publish_time, message.data))
    out: dict[str, tuple[int, str]] = {}
    for topic, entries in by_topic.items():
        entries.sort(key=lambda e: (e[0], e[2]))
        h = hashlib.sha256()
        for log_time, publish_time, data in entries:
            h.update(log_time.to_bytes(8, "big"))
            h.update(publish_time.to_bytes(8, "big"))
            h.update(data)
        out[topic] = (len(entries), h.hexdigest())
    return out


def _decode_annexb_stream(blobs: list[bytes], wanted: set[int]) -> tuple[dict[int, np.ndarray], int]:
    """Decode per-message Annex-B payloads.

    Returns ({frame_index: HxWx3 rgb} for the wanted indices, total decoded frame count).
    """
    codec = av.CodecContext.create("h264", "r")
    out: dict[int, np.ndarray] = {}
    count = 0

    def _emit(frame) -> None:
        nonlocal count
        if count in wanted:
            out[count] = frame.to_ndarray(format="rgb24")
        count += 1

    # Each blob is exactly one access unit, so feed it as a whole packet — the incremental
    # parse() API would buffer the final frame without a trailing NAL to delimit it.
    for blob in blobs:
        for frame in codec.decode(av.Packet(blob)):
            _emit(frame)
    for frame in codec.decode(None):
        _emit(frame)
    return out, count


def verify_episode(
    in_ep: Path,
    out_ep: Path,
    episode: EpisodeData,
    cam_log_times: np.ndarray,
    cfg: Config,
) -> None:
    """Hard structural checks on the written episode, plus a warn-only pixel spot-check."""
    in_files = {f.name for f in in_ep.iterdir() if f.is_file()}
    out_files = {f.name for f in out_ep.iterdir() if f.is_file()}
    # --force-timestamp-npy is the one sanctioned way the output may gain a file the
    # input lacked; every other difference in either direction is still an error.
    if cfg.force_timestamp_npy:
        in_files.add("timestamp.npy")
    if in_files != out_files:
        raise RuntimeError(f"Output file set differs from input: {in_files ^ out_files}")

    in_digests = _passthrough_digests(in_ep / "output.mcap")
    out_digests = _passthrough_digests(out_ep / "output.mcap")
    if in_digests != out_digests:
        raise RuntimeError("Passthrough messages differ between input and output output.mcap")

    decoder_factory = DecoderFactory()
    new_cams: dict[str, list[tuple[int, bytes]]] = {t: [] for t in episode.cameras}
    with open(out_ep / "output.mcap", "rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages():
            if schema.name != _CAMERA_SCHEMA_NAME:
                continue
            decoder = decoder_factory.decoder_for(channel.message_encoding, schema)
            msg = decoder(message.data)
            if message.log_time != message.publish_time or msg.timestamp.ToNanoseconds() != message.log_time:
                raise RuntimeError(f"{channel.topic}: inconsistent camera message timestamps")
            new_cams[channel.topic].append((message.log_time, bytes(msg.data)))

    expected = cam_log_times.tolist()
    for topic, entries in new_cams.items():
        entries.sort(key=lambda e: e[0])
        if [e[0] for e in entries] != expected:
            raise RuntimeError(f"{topic}: camera log_times do not match sim-state timeline")
        _, n_decoded = _decode_annexb_stream([e[1] for e in entries], wanted=set())
        if n_decoded != len(expected):
            raise RuntimeError(f"{topic}: decoded {n_decoded} frames, expected {len(expected)}")

    # timestamp.npy presence must mirror the input, unless --force-timestamp-npy asked
    # for one regardless; either way its length must match the new camera timeline.
    if (in_ep / "timestamp.npy").exists() or cfg.force_timestamp_npy:
        if not (out_ep / "timestamp.npy").exists():
            raise RuntimeError("timestamp.npy expected but was not written")
        ts_npy = np.load(out_ep / "timestamp.npy")
        if len(ts_npy) != len(expected):
            raise RuntimeError("timestamp.npy length does not match camera frame count")
    elif (out_ep / "timestamp.npy").exists():
        raise RuntimeError("timestamp.npy written but source had none")

    if cfg.pixel_check:
        _pixel_spot_check(episode, new_cams, cam_log_times)


def _pixel_spot_check(
    episode: EpisodeData,
    new_cams: dict[str, list[tuple[int, bytes]]],
    cam_log_times: np.ndarray,
) -> None:
    """Compare sampled re-rendered frames against the temporally closest original frames.

    The original render loop stamped frames *after* rendering, so an original frame depicts a
    sim state slightly before its timestamp; we therefore take the best match over a small
    window of new frames.  Warn-only: legitimate diffs come from H.264 loss and scene motion.
    """
    for topic, cam in episode.cameras.items():
        n_orig = len(cam.orig_blobs)
        sample_idx = sorted({int(q * (n_orig - 1)) for q in (0.15, 0.4, 0.65, 0.9)})
        orig_frames, _ = _decode_annexb_stream(cam.orig_blobs, wanted=set(sample_idx))

        wanted_new: set[int] = set()
        windows: dict[int, list[int]] = {}
        for i in sample_idx:
            j = int(np.argmin(np.abs(cam_log_times - cam.orig_log_times[i])))
            windows[i] = [k for k in range(j - 3, j + 3) if 0 <= k < len(cam_log_times)]
            wanted_new.update(windows[i])
        new_frames, _ = _decode_annexb_stream([e[1] for e in new_cams[topic]], wanted=wanted_new)

        diffs = []
        for i in sample_idx:
            if i not in orig_frames:
                continue
            best = min(
                float(np.abs(new_frames[k].astype(np.int16) - orig_frames[i].astype(np.int16)).mean())
                for k in windows[i]
            )
            diffs.append(best)
        mean_diff = float(np.mean(diffs)) if diffs else float("nan")
        level = logging.WARNING if not diffs or mean_diff > _PIXEL_CHECK_WARN_THRESHOLD else logging.INFO
        logger.log(level, "  pixel check %s: mean abs diff %.2f over %d frames", topic, mean_diff, len(diffs))


# ---------------------------------------------------------------------------
# Per-episode pipeline
# ---------------------------------------------------------------------------


def process_episode(in_ep: Path, cfg: Config) -> str:
    rel = in_ep.relative_to(cfg.input_root)
    out_ep = cfg.output_root / rel
    if out_ep.exists():
        if not cfg.overwrite:
            return f"SKIP (exists): {rel}"
        shutil.rmtree(out_ep)

    for required in ("output.mcap", "scene_assembled.xml", "sim_state.mcap"):
        if not (in_ep / required).exists():
            raise FileNotFoundError(f"{rel}: missing {required}")

    logger.info("Episode %s", rel)
    sim_log_times, qposes = load_sim_states(in_ep)
    episode = read_output_mcap(in_ep / "output.mcap")
    epoch_ns = recover_epoch_ns(episode, sim_log_times)
    cam_log_times = compute_camera_log_times(sim_log_times, epoch_ns)

    model = load_model(in_ep, cfg.assets_dir)
    if model.nq != qposes.shape[1]:
        raise ValueError(f"{rel}: model nq={model.nq} but sim_state qpos has {qposes.shape[1]} dims")

    cams = sorted(episode.cameras.values(), key=lambda c: c.topic)
    logger.info(
        "  %d sim states, cameras: %s (was %d frames)",
        len(qposes),
        ", ".join(f"{c.topic}->{c.cam_name}" for c in cams),
        len(cams[0].orig_log_times),
    )
    rel_times_s = (sim_log_times - sim_log_times[0]) / 1e9
    camera_packets = render_episode_frames(model, qposes, cams, rel_times_s, cfg)

    # Stage into a temp dir and rename at the end so interrupted runs never leave partial episodes.
    tmp_ep = out_ep.parent / (out_ep.name + ".tmp")
    if tmp_ep.exists():
        shutil.rmtree(tmp_ep)
    tmp_ep.mkdir(parents=True)
    try:
        write_output_mcap(tmp_ep / "output.mcap", episode, camera_packets, cam_log_times)
        # Regenerate timestamp.npy (absolute per-frame seconds) onto the new camera timeline.
        # By default only when the source carried one — never introduce a file the delivery
        # didn't have — but --force-timestamp-npy writes it for every episode.
        if (in_ep / "timestamp.npy").exists() or cfg.force_timestamp_npy:
            np.save(tmp_ep / "timestamp.npy", (cam_log_times + epoch_ns).astype(np.float64) / 1e9)
        for f in sorted(in_ep.iterdir()):
            if f.name in ("output.mcap", "timestamp.npy"):
                continue
            if f.is_file():
                shutil.copy2(f, tmp_ep / f.name)
        verify_episode(in_ep, tmp_ep, episode, cam_log_times, cfg)
        try:
            tmp_ep.rename(out_ep)
        except FileNotFoundError:
            # NFS RENAME is not idempotent: when the server applies the rename but its
            # reply is lost, the client retries, finds no source, and reports ENOENT for
            # work that actually succeeded.  Accept that only when the finished episode
            # is demonstrably in place at the destination; anything else is a real error.
            if not (out_ep / "output.mcap").exists():
                raise
            logger.warning("%s: rename returned ENOENT but episode is in place (NFS retry)", rel)
    except BaseException:
        shutil.rmtree(tmp_ep, ignore_errors=True)
        raise
    return f"OK: {rel} ({len(qposes)} frames x {len(cams)} cameras)"


def _worker(args: tuple[str, Config]) -> tuple[str, str | None]:
    """Pool worker: returns (status_line, error or None)."""
    in_ep, cfg = args
    logging.basicConfig(level=logging.INFO, format="[%(process)d] %(message)s")
    try:
        return process_episode(Path(in_ep), cfg), None
    except Exception as exc:  # noqa: BLE001 — per-episode isolation, reported in summary
        logger.exception("Episode %s failed", in_ep)
        return f"FAIL: {in_ep}", f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-render delivered sim episode cameras to exactly match sim_state.mcap"
    )
    parser.add_argument("input_root", type=Path, help="Delivered data folder (searched recursively)")
    parser.add_argument("output_root", type=Path, help="Destination folder (mirrors input structure)")
    parser.add_argument("--assets-dir", type=Path, default=_DEFAULT_ASSETS_DIR, help="xdof-sim assets dir")
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF (default: 18, as recorded)")
    parser.add_argument("--preset", default="medium", help="x264 preset (default: medium)")
    parser.add_argument("--gop", type=int, default=60, help="Keyframe interval in frames (default: 60)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel episode workers (default: 8)")
    parser.add_argument("--overwrite", action="store_true", help="Re-process episodes already in output")
    parser.add_argument("--no-pixel-check", action="store_true", help="Skip pixel spot-check vs originals")
    parser.add_argument(
        "--force-timestamp-npy",
        action="store_true",
        help="Write timestamp.npy for every episode, even when the source had none",
    )
    parser.add_argument("--episodes", default=None, help="Only process episode dirs containing this substring")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N episodes")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if input_root == output_root or input_root in output_root.parents or output_root in input_root.parents:
        parser.error("output_root must not overlap input_root")
    if not args.assets_dir.is_dir():
        parser.error(f"assets dir not found: {args.assets_dir}")

    cfg = Config(
        input_root=input_root,
        output_root=output_root,
        assets_dir=args.assets_dir.resolve(),
        crf=args.crf,
        preset=args.preset,
        gop=args.gop,
        pixel_check=not args.no_pixel_check,
        overwrite=args.overwrite,
        force_timestamp_npy=args.force_timestamp_npy,
    )

    episodes = find_episodes(input_root)
    if args.episodes:
        episodes = [e for e in episodes if args.episodes in str(e)]
    if args.limit is not None:
        episodes = episodes[: args.limit]
    if not episodes:
        logger.error("No episodes found under %s", input_root)
        sys.exit(1)
    logger.info("Found %d episodes", len(episodes))

    tasks = [(str(e), cfg) for e in episodes]
    failures: list[tuple[str, str]] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            for status, error in pool.map(_worker, tasks):
                logger.info(status)
                if error:
                    failures.append((status, error))
    else:
        for task in tasks:
            status, error = _worker(task)
            logger.info(status)
            if error:
                failures.append((status, error))

    logger.info("Done: %d ok/skipped, %d failed", len(tasks) - len(failures), len(failures))
    for status, error in failures:
        logger.error("%s — %s", status, error)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
