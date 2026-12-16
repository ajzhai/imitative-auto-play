"""Closed-loop sim-evaluation engine (controller-agnostic; no Viser import).

Drives a MuJoCo sim built from a recorded episode's ``scene_assembled.xml`` (the exact
recording scene), initializes it to a sampled start ``qpos`` from ``sim_state.mcap``, and runs a
``controller`` receding-horizon: render the 3 cameras -> sRGB -> resize 224 -> DC-AE encode ->
controller.act -> execute the first ``n_exec`` ``command_state`` actions -> replan. The same loop
serves the BC diffusion policy (``BCController``) and the world-model CEM planner (``CEMPlanner``).
Reuses ``xdof_sim.env.MuJoCoYAMEnv`` for the action/proprio conventions and rendering.

The render->encode pipeline mirrors ``rerender_sim_cameras.py`` + ``data_prep/preprocess_latents.py``
exactly so observations match the policy's training distribution.
"""

from __future__ import annotations

import io
import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import mujoco
import numpy as np
import torch
import torchvision.transforms as T
import yaml
from mcap.reader import make_reader
from PIL import Image

from world_model import ae_io
from world_model.latent_sequence_dataset import (
    _entry_train_budget, _entry_train_fraction_mode, _entry_train_fraction_seed,
    _expand_episode_spec, _resolve_data_root, _train_episode_selection)

# xdof_sim: the trimmed MuJoCo YAM simulator vendored at the repository root.
import xdof_sim  # noqa: E402
from xdof_sim.config import get_i2rt_sim_config  # noqa: E402
from xdof_sim.env import MuJoCoYAMEnv  # noqa: E402

# Same gamma LUT the recorder applied to rendered frames before encoding to video.
_SRGB_LUT = np.uint8((np.linspace(0.0, 1.0, 256) ** (1.0 / 2.2)) * 255.0 + 0.5)

# Rewrite recording-machine asset paths in scene_assembled.xml to the local xdof_sim assets.
_ASSETS_PATH_RE = re.compile(r'(?<=")/[^"]*?/xdof_sim/models/assets/')
_DEFAULT_ASSETS_DIR = Path(xdof_sim.__file__).resolve().parent / "models" / "assets"


# ── episode / scene loading ──────────────────────────────────────────────────
def load_episode_qpos(episode_dir: Path) -> np.ndarray:
    """Load ``(N, nq)`` qpos timeline from ``sim_state.mcap`` (one row per sim state)."""
    qposes: List[List[float]] = []
    with open(Path(episode_dir) / "sim_state.mcap", "rb") as f:
        for _schema, _channel, message in make_reader(f).iter_messages():
            qposes.append(json.loads(message.data)["qpos"])
    if not qposes:
        raise ValueError(f"{episode_dir}/sim_state.mcap has no messages")
    return np.asarray(qposes, dtype=np.float64)


def find_episode_dir(rerendered_root: Path, episode_id: str) -> Path:
    """Locate the rerendered episode directory for ``episode_id`` (matched by dir name)."""
    for cand in Path(rerendered_root).rglob(episode_id):
        if cand.is_dir() and (cand / "sim_state.mcap").exists() and (cand / "scene_assembled.xml").exists():
            return cand
    raise FileNotFoundError(f"No rerendered episode dir named {episode_id!r} under {rerendered_root}")


def compile_scene(scene_xml_path: Path, assets_dir: Path = _DEFAULT_ASSETS_DIR) -> mujoco.MjModel:
    """Compile a recorded ``scene_assembled.xml`` with asset paths rewritten to local ones."""
    xml = Path(scene_xml_path).read_text()
    xml = _ASSETS_PATH_RE.sub(str(assets_dir) + "/", xml)
    return mujoco.MjModel.from_xml_string(xml)


def build_env(model: mujoco.MjModel, render_height: int, render_width: int) -> MuJoCoYAMEnv:
    """Build a MuJoCoYAMEnv and bind the given (recorded-scene) model into it."""
    env = MuJoCoYAMEnv(
        config=get_i2rt_sim_config(),
        render_cameras=True,
        camera_backend="mujoco",
        camera_height=render_height,
        camera_width=render_width,
    )
    env.reload_from_model(model)  # rebuilds renderer + index maps for this scene
    return env


def free_body_qposadrs(model: mujoco.MjModel) -> List[Tuple[str, int]]:
    """``[(body name, qpos address)]`` for every free joint, in model order.

    These are the scene's movable objects. The demo tasks differ a lot in how many there are --
    mug: 1 (``mug_1``); bottle: 2 (``bin_container``, ``bottle_1``); sweep: 9 (``brush``,
    ``dustpan``, ``trash_1..7``) -- so any object metric has to handle a list, not a single body.
    """
    out: List[Tuple[str, int]] = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            bid = int(model.jnt_bodyid[j])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body{bid}"
            out.append((str(name), int(model.jnt_qposadr[j])))
    return out


def free_joint_qposadr(model: mujoco.MjModel) -> Optional[int]:
    """qpos address of the FIRST free joint, or None. Back-compat shim: prefer
    :func:`free_body_qposadrs`, which sees every object rather than whichever one MuJoCo lists
    first (``bin_container`` for bottle, ``brush`` for sweep -- rarely the one you meant)."""
    adrs = free_body_qposadrs(model)
    return adrs[0][1] if adrs else None


def select_object_bodies(bodies: List[Tuple[str, int]], ref_qpos: np.ndarray,
                        names: Optional[Sequence[str]] = None,
                        z_max: Optional[float] = None) -> List[Tuple[str, int]]:
    """Which free bodies the object metric should count, for THIS episode's goal pose.

    Scenes carry objects that are not in play: the sweep task parks 6 of its 9 trash pieces 3-113 m
    off-scene (and they drift tens of metres), so summing over every free body would bury the brush
    and dustpan under ~200 m of junk. Which pieces are parked varies per episode, so a static
    allowlist is not enough -- hence the geometric rule.

      ``names``    explicit allowlist (exact body names); everything else is dropped.
      ``z_max``     drop bodies whose height exceeds this in ANY of the reference poses (the demo
                    table top is ~0.77 m, parked objects start at 2.7 m and up, so 2.0 separates
                    them). Testing every reference pose -- not just the goal -- matters: a parked
                    object drifts, and one that happens to pass through low z at the goal frame
                    while sitting 40 m away at the start would otherwise be counted.
      ``ref_qpos``  one qpos row, or a stack of rows that must ALL satisfy ``z_max``.

    Both filters default to off, which counts every free body -- correct for mug (1), bottle (2).
    """
    out = list(bodies)
    if names is not None:
        want = set(names)
        missing = want - {n for n, _ in out}
        if missing:
            raise ValueError(f"object_bodies names not present in the scene: {sorted(missing)}; "
                             f"scene has {[n for n, _ in out]}")
        out = [(n, a) for n, a in out if n in want]
    if z_max is not None:
        refs = np.atleast_2d(np.asarray(ref_qpos))
        out = [(n, a) for n, a in out if float(refs[:, a + 2].max()) <= float(z_max)]
    return out


def object_pose_errors(qpos: np.ndarray, goal_poses: List[np.ndarray],
                       adrs: List[int]) -> Tuple[float, float, List[float], List[float]]:
    """Per-object position/angle error to the goal pose, and their sums.

    Returns ``(pos_sum, ang_sum, pos_per_body, ang_per_body)``. Summing (rather than averaging)
    keeps a scene's total object displacement comparable across goals within that scene; it is NOT
    comparable across scenes with different object counts. The per-body lists are returned so any
    other reduction -- a subset, a max, a mean -- can be recomputed from the saved metrics without
    re-running anything.
    """
    pos, ang = [], []
    for adr, gp in zip(adrs, goal_poses):
        pos.append(float(np.linalg.norm(qpos[adr : adr + 3] - gp[:3])))
        ang.append(_quat_geodesic(qpos[adr + 3 : adr + 7], gp[3:]))
    return float(sum(pos)), float(sum(ang)), pos, ang


def proprio_timeline(env: MuJoCoYAMEnv, qpos: np.ndarray) -> np.ndarray:
    """``(N, nq)`` qpos -> ``(N, Dp)`` policy-space proprio, vectorized.

    The same projection ``env.get_state()`` applies per step, so a distance computed on this is
    exactly the ``proprio_dist`` the rollout will report -- which is what makes it usable as a
    start/goal movement filter. Uses the CURRENTLY loaded model's joint indices, so every episode
    fed through one env must share its qpos layout (true within a task; a mixed-task mixture is
    rejected by the caller).
    """
    from xdof_sim.env import project_policy_state_batch  # noqa: PLC0415
    return project_policy_state_batch(np.asarray(qpos), env._qpos_indices, env._gripper_indices)


def set_qpos(env: MuJoCoYAMEnv, qpos_row: np.ndarray) -> None:
    """Reset the sim to a full recorded qpos (zero velocity)."""
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[:] = qpos_row
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


# ── observation pipeline ──────────────────────────────────────────────────────
def render_cameras_raw(env: MuJoCoYAMEnv, mujoco_cams: List[str]) -> List[np.ndarray]:
    """Render each MuJoCo camera at the current sim state -> list of sRGB ``(H,W,3)`` uint8."""
    out = []
    for mcam in mujoco_cams:
        env.renderer.update_scene(env.data, camera=mcam)
        # ``np.take`` over ``_SRGB_LUT[...]`` fancy indexing: byte-identical (a uint8 index can
        # never be out of range) but ~2.6x faster, and it dominates this function — the GL render
        # is ~1.4ms for all three cameras against ~1.2ms of LUT *per* camera. It is also the
        # largest GIL-holding block in the rollout, so it decides how well collection threads
        # overlap (see sim.collect_auto_play).
        out.append(np.take(_SRGB_LUT, env.renderer.render()))  # apply the recorder's sRGB LUT
    return out


def training_pil(img: np.ndarray, image_size: int = 224, jpeg_quality: int = 95) -> Image.Image:
    """sRGB ``(H,W,3)`` uint8 -> the PIL image the training data stores for that frame.

    Reproduces the exact training-image creation so eval observations match the policy's
    inputs (modulo the original H.264 codec, which a single fresh render can't replicate):
    ``mcap_to_hdf5._encode_jpeg`` resizes with ``PIL Image.resize((S,S), BICUBIC)`` and then
    writes JPEG-``quality`` (the data was built with quality=95); PIL resamples + clamps in
    uint8 (no overshoot). Both observation modes go through this one function, so the pixels a
    latent policy encodes and the pixels an image policy sees are identical.
    """
    pil = Image.fromarray(img)
    if pil.size != (image_size, image_size):
        pil = pil.resize((image_size, image_size), Image.BICUBIC)  # matches the h5 conversion
    if jpeg_quality > 0:
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=int(jpeg_quality))
        buf.seek(0)
        pil = Image.open(buf).convert("RGB")
    return pil


def encode_obs(
    raw_imgs: List[np.ndarray], aes: list, device: torch.device,
    image_size: int = 224, jpeg_quality: int = 95,
) -> torch.Tensor:
    """sRGB ``(H,W,3)`` uint8 per camera -> ``(V, C, h, w)`` DC-AE latents (training camera order).

    ``preprocess_latents._Encoder.encode``: ``ToTensor`` -> ``[0,1]`` -> ``dc_ae.encode``.
    """
    lat = []
    for img, ae in zip(raw_imgs, aes):
        pil = training_pil(img, image_size, jpeg_quality)
        x = T.functional.to_tensor(pil).unsqueeze(0).to(device)  # (1,3,S,S) in [0,1]
        lat.append(ae_io.encode_latents(ae, x)[0])  # (C,h,w)
    return torch.stack(lat, dim=0)


def preprocess_images(raw_imgs: List[np.ndarray], image_size: int = 224,
                      jpeg_quality: int = 95) -> np.ndarray:
    """sRGB ``(H,W,3)`` uint8 per camera -> ``(V, 3, S, S)`` uint8.

    Byte-for-byte what ``policy.image_dataset.GoalConditionedImageDataset`` yields per frame, so an
    image-observation policy sees the same pixel pipeline at eval as in training. No AE involved.
    """
    out = [np.asarray(training_pil(img, image_size, jpeg_quality), dtype=np.uint8).transpose(2, 0, 1)
           for img in raw_imgs]
    return np.stack(out, axis=0)


def encode_obs_images(raw_imgs: List[np.ndarray], device: torch.device,
                      image_size: int = 224, jpeg_quality: int = 95) -> torch.Tensor:
    """``preprocess_images`` as a ``(V, 3, S, S)`` uint8 tensor on ``device``.

    The image-mode counterpart of :func:`encode_obs`: the policy's own backbone does the encoding,
    so there is nothing to load and no autoencoder dependency.
    """
    return torch.from_numpy(preprocess_images(raw_imgs, image_size, jpeg_quality)).to(device)


# ── metrics ───────────────────────────────────────────────────────────────────
def _quat_geodesic(q: np.ndarray, qg: np.ndarray) -> float:
    """Angle (rad) between two unit quaternions (wxyz), in [0, pi]."""
    q = q / (np.linalg.norm(q) + 1e-9)
    qg = qg / (np.linalg.norm(qg) + 1e-9)
    return float(2.0 * np.arccos(np.clip(abs(float(q @ qg)), 0.0, 1.0)))


# ── rollout ───────────────────────────────────────────────────────────────────
@torch.no_grad()
def rollout(
    env: MuJoCoYAMEnv,
    controller,
    qpos: np.ndarray,
    s0: int,
    g: int,
    *,
    mujoco_cams: List[str],
    aes: Optional[list],
    device: torch.device,
    image_size: int = 224,
    n_exec: int = 8,
    max_steps: int = 120,
    jpeg_quality: int = 95,
    compute_latent_metric: bool = False,
    on_step: Optional[Callable[[List[np.ndarray], np.ndarray], None]] = None,
    object_bodies: Optional[Sequence[str]] = None,
    object_z_max: Optional[float] = None,
) -> Dict:
    """Run a ``controller`` closed-loop from start ``s0`` toward goal frame ``g`` (receding
    horizon). The controller maps the recent observation history + goal to an action chunk;
    both the BC policy and the CEM planner implement it. Metrics/montage are controller-agnostic.

    ``controller`` exposes ``.n_history`` (frames of context it needs), ``.reset(goal)`` (goal =
    ``{"lat":(1,V,C,h,w),"proprio":(1,Dp),"rgb":[V imgs],"dt":frames to the goal}``), and
    ``.act(history) -> chunk
    (H_a, A)``, where ``history`` is the last ``n_history`` per-step obs dicts
    ``{"raw":[V imgs], "proprio":(Dp,), "action":(A,)}`` (oldest first), bootstrapped from the
    recorded frames preceding ``s0``.

    Returns executed ``actions (T,14)``, ``qpos (T,nq)`` history, and per-state metrics (proprio L2,
    RGB abs error, mug pose error, and — when ``compute_latent_metric`` — latent L2 to the goal)
    measured at the START state and after each of the ``T`` control steps (so length ``T+1``;
    ``metric[0]`` is the pre-action distance), one montage frame each, and goal images.
    ``on_step(raw_images, proprio)`` (optional) is called once per recorded state — at ``t=0``
    before any action, then after each executed control step, so it fires ``executed + 1``
    times — with the full-resolution renders this step already produced and the 14-D proprio.
    It exists so a caller can keep the per-step observations, which this function otherwise
    discards (it returns only downscaled montages); ``sim.make_eval_set`` uses it. Leaving it
    ``None`` changes nothing.

    """
    if compute_latent_metric and aes is None:
        raise ValueError(
            "compute_latent_metric=True needs the DC-AEs, but none were loaded. Set "
            "latent_metric: false in the eval config (the DC-AE latent L2 is not a meaningful "
            "distance for an image-observation policy anyway)."
        )
    goal_qpos = qpos[g]
    obj = select_object_bodies(free_body_qposadrs(env.model), np.stack([qpos[s0], goal_qpos]),
                               object_bodies, object_z_max)
    obj_names, obj_adrs = [n for n, _ in obj], [a for _, a in obj]

    # Goal observation: render+encode the goal qpos once.
    set_qpos(env, goal_qpos)
    goal_raw = render_cameras_raw(env, mujoco_cams)
    # ``aes=None`` (image-observation policy): nothing on this path needs a DC-AE, and the
    # controller re-derives its goal from ``goal["rgb"]``.
    goal_lat = (encode_obs(goal_raw, aes, device, image_size, jpeg_quality).unsqueeze(0)
                if aes is not None else None)  # (1,V,C,h,w)
    goal_proprio_np = env.project_state_from_qpos(goal_qpos.astype(np.float64))
    goal_proprio = torch.from_numpy(goal_proprio_np)[None].to(device)  # (1,14)
    goal_objs = [goal_qpos[a : a + 7] for a in obj_adrs]
    goal_mug = goal_objs[0] if goal_objs else None  # back-compat: goal["mug"] = the FIRST object

    goal_rgb_f = [g.astype(np.float32) for g in goal_raw]  # for RGB abs error
    # goal["mug"] is the GT goal mug pose (7-D free-joint qpos); used by the privileged controller to
    # score candidates on true mug distance. Other controllers ignore it (they read specific keys).
    # "dt" = frames from the start to the goal, the same quantity the dataset calls goal_dt.
    controller.reset({"lat": goal_lat, "proprio": goal_proprio, "rgb": goal_raw, "mug": goal_mug,
                      "dt": int(g - s0)})

    # Bootstrap the observation history from the recorded frames s0-n_history+1 .. s0
    # (proxy context action = the frame's proprio ≈ hold-pose command).
    nh = int(controller.n_history)
    history: deque = deque(maxlen=nh)
    for f in range(s0 - nh + 1, s0 + 1):
        set_qpos(env, qpos[max(f, 0)])
        prop = env.get_state().astype(np.float32)
        history.append({"raw": render_cameras_raw(env, mujoco_cams),
                        "proprio": prop, "action": prop.copy()})

    # Start.
    set_qpos(env, qpos[s0])
    actions_log, qpos_log = [], []
    proprio_dist, rgb_err, obj_pos_err, obj_ang_err, latent_dist = [], [], [], [], []
    obj_pos_by_body = {n: [] for n in obj_names}
    obj_ang_by_body = {n: [] for n in obj_names}
    montage_frames = []

    def record():
        """Append goal-distance metrics + a montage frame for the CURRENT sim state, and return the
        rendered cameras (reused for the next history entry). Called once at the start — BEFORE any
        action, so metric[0] is the true start distance — and after each executed control step, so
        each series has length (executed steps + 1)."""
        q = np.asarray(env.data.qpos, dtype=np.float64).copy()
        proprio_dist.append(float(np.linalg.norm(env.get_state() - goal_proprio_np)))
        if goal_objs:
            ps, as_, pb, ab = object_pose_errors(q, goal_objs, obj_adrs)
            obj_pos_err.append(ps)
            obj_ang_err.append(as_)
            for name, vp, va in zip(obj_names, pb, ab):
                obj_pos_by_body[name].append(vp)
                obj_ang_by_body[name].append(va)
        # Render current cameras once, reused for: the montage, the RGB error, the latent metric,
        # and (in the step loop) the next observation-history entry.
        cur_raw = render_cameras_raw(env, mujoco_cams)
        montage_frames.append(_montage(cur_raw, goal_raw))
        rgb_err.append(float(np.mean([np.abs(c.astype(np.float32) - gf)  # mean |cur-goal| in [0,1]
                                      for c, gf in zip(cur_raw, goal_rgb_f)])) / 255.0)
        if compute_latent_metric:  # expensive: a DC-AE encode every control step
            cur_lat = encode_obs(cur_raw, aes, device, image_size, jpeg_quality)
            latent_dist.append(float(torch.linalg.norm((cur_lat - goal_lat[0]).flatten())))
        if on_step is not None:  # hand the caller the frames + proprio this call already produced
            on_step(cur_raw, env.get_state().astype(np.float32))
        return cur_raw

    record()  # t=0: the start state, before any action (so metric[0] is the pre-action distance)
    produced = 0
    while produced < max_steps:
        chunk = np.asarray(controller.act(list(history)), dtype=np.float32)  # (H_a, A)

        for i in range(min(n_exec, max_steps - produced, len(chunk))):
            action = chunk[i].copy()
            for gi in env._gripper_indices:  # keep gripper command in [0,1]
                action[gi] = float(np.clip(action[gi], 0.0, 1.0))
            env._step_single(action.astype(np.float32))
            actions_log.append(action)
            qpos_log.append(np.asarray(env.data.qpos, dtype=np.float64).copy())
            cur_raw_step = record()  # metrics + montage for the post-step state
            history.append({"raw": cur_raw_step,
                            "proprio": env.get_state().astype(np.float32),
                            "action": action.astype(np.float32)})
            produced += 1

    metrics = {
        "proprio_dist": proprio_dist,
        "rgb_err": rgb_err,
        # Summed over EVERY free body in the scene (1 for mug, 2 for bottle, 9 for sweep).
        "obj_pos_err": obj_pos_err,
        "obj_ang_err": obj_ang_err,
        "obj_names": list(obj_names),
        "obj_pos_err_by_body": obj_pos_by_body,
        "obj_ang_err_by_body": obj_ang_by_body,
        # Aliases under the old single-object names so existing consumers keep working.
        "mug_pos_err": obj_pos_err,
        "mug_ang_err": obj_ang_err,
        "s0": int(s0), "g": int(g), "goal_dt": int(g - s0),
    }
    if compute_latent_metric:
        metrics["latent_dist"] = latent_dist
    return {
        "actions": np.asarray(actions_log, dtype=np.float32),
        "qpos": np.asarray(qpos_log, dtype=np.float64),
        "start_qpos": qpos[s0].astype(np.float64),
        "metrics": metrics,
        "montage_frames": montage_frames,
        "goal_images": goal_raw,
        "mujoco_cams": list(mujoco_cams),
    }


@torch.no_grad()
def rollout_multigoal(
    env: MuJoCoYAMEnv,
    controller,
    qpos: np.ndarray,
    s0: int,
    goal_frames: List[int],
    *,
    mujoco_cams: List[str],
    aes: Optional[list],
    device: torch.device,
    image_size: int = 224,
    n_exec: int = 8,
    max_steps_per_goal: int = 60,
    jpeg_quality: int = 95,
    compute_latent_metric: bool = False,
    object_bodies: Optional[Sequence[str]] = None,
    object_z_max: Optional[float] = None,
) -> Dict:
    """Sequential multi-goal rollout. From ``s0`` the controller chases ``goal_frames[0]`` for
    ``max_steps_per_goal`` control steps (receding horizon), then switches to ``goal_frames[1]`` from
    wherever the sim is — the sim runs CONTINUOUSLY across goals, only the goal changes — and so on.
    Distances are measured vs the CURRENT goal each step; the returned ``summary`` averages each
    metric's per-goal {start, final, min} across the goals. Same controller interface as ``rollout``.
    """
    if compute_latent_metric and aes is None:
        raise ValueError(
            "compute_latent_metric=True needs the DC-AEs; set latent_metric: false for an "
            "image-observation policy."
        )
    obj = select_object_bodies(free_body_qposadrs(env.model),
                               np.stack([qpos[s0]] + [qpos[g] for g in goal_frames]),
                               object_bodies, object_z_max)
    obj_names, obj_adrs = [n for n, _ in obj], [a for _, a in obj]

    # Pre-render each goal's observation ONCE (set_qpos moves the sim, so we must render every goal
    # up front and never touch the sim for a goal again — the ongoing rollout state must not move).
    goal_data = []
    for gf in goal_frames:
        gq = qpos[gf]
        set_qpos(env, gq)
        graw = render_cameras_raw(env, mujoco_cams)
        gprop = env.project_state_from_qpos(gq.astype(np.float64))
        goal_data.append({
            "raw": graw,
            "lat": (encode_obs(graw, aes, device, image_size, jpeg_quality).unsqueeze(0)
                    if aes is not None else None),
            "prop_np": gprop, "prop": torch.from_numpy(gprop)[None].to(device),
            "dt": int(gf - s0),
            "objects": [gq[a : a + 7] for a in obj_adrs],
            "mug": gq[obj_adrs[0] : obj_adrs[0] + 7] if obj_adrs else None,  # back-compat
            "rgb_f": [c.astype(np.float32) for c in graw],
        })

    # Bootstrap history from the recorded frames preceding s0, then start the (continuous) rollout.
    nh = int(controller.n_history)
    history: deque = deque(maxlen=nh)
    for f in range(s0 - nh + 1, s0 + 1):
        set_qpos(env, qpos[max(f, 0)])
        prop = env.get_state().astype(np.float32)
        history.append({"raw": render_cameras_raw(env, mujoco_cams),
                        "proprio": prop, "action": prop.copy()})
    set_qpos(env, qpos[s0])

    proprio_dist, rgb_err, obj_pos_err, obj_ang_err, latent_dist = [], [], [], [], []
    obj_pos_by_body = {n: [] for n in obj_names}
    obj_ang_by_body = {n: [] for n in obj_names}
    montage_frames, goal_idx = [], []
    actions_log, qpos_log = [], []

    def record(gd, gi):
        q = np.asarray(env.data.qpos, dtype=np.float64).copy()
        proprio_dist.append(float(np.linalg.norm(env.get_state() - gd["prop_np"])))
        if gd["objects"]:
            ps, as_, pb, ab = object_pose_errors(q, gd["objects"], obj_adrs)
            obj_pos_err.append(ps)
            obj_ang_err.append(as_)
            for name, vp, va in zip(obj_names, pb, ab):
                obj_pos_by_body[name].append(vp)
                obj_ang_by_body[name].append(va)
        cur_raw = render_cameras_raw(env, mujoco_cams)
        montage_frames.append(_montage(cur_raw, gd["raw"]))
        rgb_err.append(float(np.mean([np.abs(c.astype(np.float32) - gf)
                                      for c, gf in zip(cur_raw, gd["rgb_f"])])) / 255.0)
        if compute_latent_metric:
            cur_lat = encode_obs(cur_raw, aes, device, image_size, jpeg_quality)
            latent_dist.append(float(torch.linalg.norm((cur_lat - gd["lat"][0]).flatten())))
        goal_idx.append(gi)
        return cur_raw

    seg_bounds = []  # (first_index, last_index) into the per-step lists, per goal segment
    for gi, gd in enumerate(goal_data):
        controller.reset({"lat": gd["lat"], "proprio": gd["prop"], "rgb": gd["raw"],
                          "mug": gd["mug"], "objects": gd["objects"], "dt": gd["dt"]})
        seg_start = len(proprio_dist)
        record(gd, gi)  # pre-action distance to this goal (the segment's "start")
        produced = 0
        while produced < max_steps_per_goal:
            chunk = np.asarray(controller.act(list(history)), dtype=np.float32)
            for i in range(min(n_exec, max_steps_per_goal - produced, len(chunk))):
                action = chunk[i].copy()
                for gj in env._gripper_indices:
                    action[gj] = float(np.clip(action[gj], 0.0, 1.0))
                env._step_single(action.astype(np.float32))
                actions_log.append(action)
                qpos_log.append(np.asarray(env.data.qpos, dtype=np.float64).copy())
                cur_raw = record(gd, gi)
                history.append({"raw": cur_raw, "proprio": env.get_state().astype(np.float32),
                                "action": action.astype(np.float32)})
                produced += 1
        seg_bounds.append((seg_start, len(proprio_dist) - 1))

    # Summary: per goal take {start, final, min} of each metric over its segment, then mean across goals.
    summary = {}
    for base, series, has in [("proprio", proprio_dist, True), ("rgb", rgb_err, True),
                              ("obj_pos", obj_pos_err, bool(obj_adrs)),
                              ("obj_ang", obj_ang_err, bool(obj_adrs)),
                              ("latent", latent_dist, compute_latent_metric)]:
        if not has or not series:
            continue
        starts = [series[a] for a, _ in seg_bounds]
        finals = [series[b] for _, b in seg_bounds]
        mins = [min(series[a : b + 1]) for a, b in seg_bounds]
        summary[f"{base}_start"] = float(np.mean(starts))
        summary[f"{base}_final"] = float(np.mean(finals))
        summary[f"{base}_min"] = float(np.mean(mins))
    summary["n_goals"] = len(goal_frames)

    metrics = {
        "proprio_dist": proprio_dist, "rgb_err": rgb_err,
        "obj_pos_err": obj_pos_err, "obj_ang_err": obj_ang_err,
        "obj_names": list(obj_names),
        "obj_pos_err_by_body": obj_pos_by_body, "obj_ang_err_by_body": obj_ang_by_body,
        "mug_pos_err": obj_pos_err, "mug_ang_err": obj_ang_err,  # back-compat aliases
        "goal_idx": goal_idx, "seg_bounds": seg_bounds,
        "s0": int(s0), "goal_frames": [int(g) for g in goal_frames],
    }
    if compute_latent_metric:
        metrics["latent_dist"] = latent_dist
    return {
        "actions": np.asarray(actions_log, dtype=np.float32),
        "qpos": np.asarray(qpos_log, dtype=np.float64),
        "start_qpos": qpos[s0].astype(np.float64),
        "metrics": metrics, "summary": summary,
        "montage_frames": montage_frames,
        "goal_images": goal_data[0]["raw"],  # first goal, for goal.png
        "mujoco_cams": list(mujoco_cams),
    }


def _montage(cur_raw: List[np.ndarray], goal_raw: List[np.ndarray], max_width: int = 1080) -> np.ndarray:
    """Stack current cameras (top row) over goal cameras (bottom row), downscaled to
    ``<= max_width`` to bound per-frame memory/file size for the 30 Hz video."""
    top = np.concatenate(cur_raw, axis=1)
    bot = np.concatenate(goal_raw, axis=1)
    m = np.concatenate([top, bot], axis=0)
    if m.shape[1] > max_width:
        h = int(round(m.shape[0] * max_width / m.shape[1]))
        m = np.asarray(Image.fromarray(m).resize((max_width, h), Image.BILINEAR))
    return m


# ── episode selection (by train/val split) ─────────────────────────────────────
def select_episodes(mixture_config: str, split: str = "val") -> Tuple[List[dict], dict, List[str]]:
    """Parse the mixture config -> (list of episodes for ``split``, AE spec, camera list).

    Each episode dict: ``{episode_id, wm_latents_dir, ep_offset, ep_len}``. The AE spec maps each
    training camera -> its DC-AE checkpoint path (shared across files; from the first file's
    ``meta.json["ae"]``). ``split`` mirrors ``MixedLatentSequenceDataset.from_config`` exactly:

      - ``"val"``   : the trailing ``val_episodes`` of each file (files with ``val_episodes==0`` are
                      skipped) — the held-out set.
      - ``"train"`` : the leading ``total - val_episodes`` of every file (the episodes the policy /
                      world model were trained on), further trimmed to the file's
                      ``train_fraction`` / ``train_episodes`` / ``train_hours`` (one of them,
                      top-level default and/or per file, default ``train_fraction: 1.0``).
      - ``"all"``   : every episode (no budget applies, so under any budget below the full set
                      ``"all"`` is a superset of ``"train"`` + ``"val"``).

    Per-file ``exclude_episodes`` (absolute indices) are dropped from whichever split, matching the
    datasets. Each file's ``path`` is redirected to ``$WM_DATA_ROOT`` (by basename) when that env
    var is set — the same convention ``LatentSequenceDataset`` uses — so a config with absolute
    wm_latents paths baked in still resolves on a machine where the data lives elsewhere.
    """
    if split not in ("val", "train", "all"):
        raise ValueError(f"split must be 'val', 'train', or 'all', got {split!r}")
    with open(mixture_config) as f:
        cfg = yaml.safe_load(f)
    episodes: List[dict] = []
    ae_spec, cameras = None, None
    for entry in cfg["files"]:
        wm_dir = _resolve_data_root([entry["path"]])[0]  # honor $WM_DATA_ROOT (basename match)
        vc = int(entry.get("val_episodes", 0))
        with open(wm_dir / "meta.json") as f:
            meta = json.load(f)
        if ae_spec is None:
            # Image-only directories (data_prep/prepare_image_dataset.py) carry no encoder
            # provenance; an image-observation eval does not need one (need_aes=False).
            ae_spec = ({c: meta["ae"][c]["checkpoint"] for c in meta["cameras"]}
                       if "ae" in meta else None)
            cameras = list(meta["cameras"])
        ids, ep_len, ep_off = meta["episode_ids"], meta["ep_len"], meta["ep_offset"]
        total = len(ids)
        excluded = _expand_episode_spec(entry.get("exclude_episodes"))
        oob = sorted(e for e in excluded if e < 0 or e >= total)
        if oob:
            raise ValueError(f"exclude_episodes {oob} out of range [0, {total}) for {wm_dir.name}.")
        if split == "val":
            if vc <= 0:
                continue
            idx_range = range(total - vc, total)
        elif split == "train":
            (lo, hi), extra = _train_episode_selection(
                wm_dir.name, total, vc, _entry_train_budget(cfg, entry),
                _entry_train_fraction_mode(cfg, entry),
                _entry_train_fraction_seed(cfg, entry), data_dir=wm_dir)
            idx_range, excluded = range(lo, hi), excluded | extra
        else:  # all
            idx_range = range(0, total)
        for k in idx_range:
            if k in excluded:
                continue
            episodes.append({"episode_id": ids[k], "wm_latents_dir": str(wm_dir),
                             "ep_offset": int(ep_off[k]), "ep_len": int(ep_len[k])})
    if not episodes:
        raise ValueError(f"No {split!r} episodes in {mixture_config}")
    return episodes, ae_spec, cameras


def held_out_episodes(mixture_config: str) -> Tuple[List[dict], dict, List[str]]:
    """Back-compat alias for the held-out (``"val"``) split; see :func:`select_episodes`."""
    return select_episodes(mixture_config, "val")
