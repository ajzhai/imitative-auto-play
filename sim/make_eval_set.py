#!/usr/bin/env python3
"""Build an evaluation dataset for the ACTION-CONDITIONED world model.

Samples ``num_pairs`` held-out ``(start, goal)`` pairs at a fixed timestep distance ``k``, asks the
trained goal-conditioned BC policy for ONE action chunk per pair, executes that whole chunk
open-loop in MuJoCo (no replanning), and records what actually happened. The result is a fixed
benchmark of (context observations, action sequence, true outcome) triples: exactly what a world
model must predict, on the action distribution the BC policy actually produces.

Why the BC policy and not random actions: a WM that will be used to evaluate or plan for this policy
should be measured on the actions it will actually be asked about.

Two movement filters keep the benchmark off near-stationary starts, the same pair ``run_eval``
applies (``sim.eval_common``), so a dataset built here and a closed-loop eval can be held to the
same standard:

  ``min_proprio_delta``  ``||proprio[g] - proprio[s0]||_2``, from the preprocessed
                         ``state/*_arm_proprio.npy`` arrays -- BITWISE equal to
                         ``env.project_state_from_qpos(qpos[t])`` (verified on this data), so it
                         costs no simulation and still means exactly what it says.
  ``min_object_delta``   summed displacement of the scene's free bodies, from the recorded qpos.
                         The proprio filter cannot stand in for this: an arm can swing a long way
                         while every object stays put, which is a reach, not a manipulation.
                         ``object_bodies`` / ``object_z_max`` choose which bodies count, exactly as
                         ``sim_eval.select_object_bodies`` does -- needed because the sweep scene
                         parks 6 of its 9 trash pieces off-scene and lets them drift.

Both are evaluated vectorized over every candidate start, so there is no rejection loop.

Frame layout per pair (``T = num_context + action_horizon``; with the defaults 2 + 30 = 32):

    t = 0 .. num_context-2   demo frames s0-num_context+1 .. s0-1   (real context, the BC never sees them)
    t = num_context-1        demo frame s0                          (what the BC was conditioned on)
    t = num_context .. T-1   simulated outcome of actions[0..H-1]

With ``num_context: 2`` that is 32 frames and 32 action rows, which is exactly
``num_hist(2) + horizon(30)`` -- the shape ``GenerativeWorldModel.rollout`` demands, so the pair drops
into ``wm.rollout(latents[:, :2], proprio[:, :2], action, 30)`` with no reindexing.

Output is the standard ``mcap_to_hdf5`` schema (one pair = one "episode") plus extra groups, so
``data_prep/preprocess_latents.py`` can encode it to DC-AE latents later and
``data_prep/prepare_image_dataset.py`` can index it, both unchanged.

REPRODUCIBILITY: pair SELECTION (episodes, s0, g, quotas) is exactly reproducible from ``seed`` --
it is pure numpy. The rendered pixels are NOT bitwise reproducible: MuJoCo's EGL renderer returns
a few dozen differing pixels (of 307k) for an identical sim state, which perturbs the policy's
features and yields ~1e-4 differences in the sampled actions. ``pairs/noise_seed`` pins the part
that is ours to control (the diffusion noise draw).

    MUJOCO_GL=egl python -m sim.make_eval_set \\
        --config configs/eval_sets/bottle.yaml
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
# Rebuilding an image-observation policy must never hit the network (see policy/load.py).
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import h5py
import mujoco
import numpy as np
import torch
import yaml

from sim import sim_eval as se
from sim.controllers import BCController
from sim.eval_common import save_rollout_video
from policy.load import load_policy
from sim.h5_writer import H5EpisodeWriter, encode_jpeg, git_sha

_FULLPHYSICS = mujoco.mjtState.mjSTATE_FULLPHYSICS
_NS_PER_FRAME = 33_333_333  # 30 Hz, the cadence env._step_single advances (matches collect_wm_data)


# ── episode context ────────────────────────────────────────────────────────────
@dataclass
class EpisodeCtx:
    """Everything about one held-out source episode, loaded once."""
    index: int
    episode_id: str
    wm_dir: str
    ep_offset: int
    ep_len: int
    ep_dir: Path
    instruction: str
    qpos: np.ndarray      # (N, nq) float64, from sim_state.mcap
    proprio: np.ndarray   # (N, Dp) float32, concatenated proprio_keys
    command: np.ndarray   # (N, Da) float32, concatenated action_keys


@dataclass
class PairSpec:
    ep_index: int
    s0: int
    g: int
    delta: float
    delta_parts: Tuple[float, float, float]
    obj_delta: float = 0.0        # summed object displacement s0 -> g, metres
    n_objects: int = 0            # free bodies counted for this pair (varies per episode for sweep)
    noise_seed: int = 0
    substituted_for: Optional[int] = None


def index_episode_dirs(rerendered_root: str) -> Dict[str, Path]:
    """``episode_id -> dir``, from ONE rglob of the whole root.

    ``sim_eval.find_episode_dir`` rglobs per call; at 500 pairs that is minutes of NFS tree walking.
    Same idiom as ``rl/sim_env.py``.
    """
    root = Path(rerendered_root)
    if not root.is_dir():
        raise FileNotFoundError(f"rerendered_root {root} does not exist")
    dirs = {p.parent.name: p.parent for p in root.rglob("sim_state.mcap")
            if (p.parent / "scene_assembled.xml").exists()}
    if not dirs:
        raise FileNotFoundError(f"no episode dirs (sim_state.mcap + scene_assembled.xml) under {root}")
    return dirs


def _stream_dim(wm_dir: Path, key: str) -> int:
    """Width of one ``state/<key>.npy`` stream, read from the .npy header (no data loaded).

    Needed to split the concatenated proprio/command vectors back into per-key streams on the way
    out, so the h5 carries the same key names and widths the source data uses.
    """
    return int(np.load(wm_dir / "state" / f"{key}.npy", mmap_mode="r").shape[1])


def _concat_streams(wm_dir: Path, keys: Sequence[str], lo: int, hi: int) -> np.ndarray:
    """``[lo, hi)`` of ``state/<key>.npy`` concatenated in KEY ORDER -- the same concatenation
    ``policy.dataset._load_stream`` does, so these are the vectors the BC actually trained on."""
    parts = []
    for k in keys:
        path = wm_dir / "state" / f"{k}.npy"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; check proprio_keys/action_keys against the data")
        parts.append(np.asarray(np.load(path, mmap_mode="r")[lo:hi], dtype=np.float32))
    return np.concatenate(parts, axis=1)


def load_episode_ctx(cfg: dict, proprio_keys: Sequence[str], action_keys: Sequence[str]
                     ) -> Tuple[List[EpisodeCtx], List[str]]:
    """Resolve the split and eagerly load each episode's qpos / proprio / command streams."""
    split = str(cfg.get("split", "val"))
    episodes, _ae_spec, cameras = se.select_episodes(cfg["mixture_config"], split)
    if split != "val":
        print(f"[wm-eval] !! split={split!r}: these pairs are NOT held out from the BC policy. "
              f"Only 'val' gives a clean benchmark.", flush=True)
    ep_dirs = index_episode_dirs(cfg["rerendered_root"])

    ctxs: List[EpisodeCtx] = []
    instr_cache: Dict[str, List[str]] = {}
    for i, ep in enumerate(episodes):
        eid, wm_dir = ep["episode_id"], Path(ep["wm_latents_dir"])
        if eid not in ep_dirs:
            raise FileNotFoundError(f"episode {eid} has no rerendered dir under {cfg['rerendered_root']}")
        qpos = se.load_episode_qpos(ep_dirs[eid])
        if qpos.shape[0] != int(ep["ep_len"]):
            raise ValueError(
                f"{eid}: sim_state.mcap has {qpos.shape[0]} qpos rows but meta.json says "
                f"ep_len={ep['ep_len']}. Every s0/g index here assumes they are the same timeline."
            )
        off, n = int(ep["ep_offset"]), int(ep["ep_len"])
        if str(wm_dir) not in instr_cache:
            meta = json.loads((wm_dir / "meta.json").read_text())
            instr_cache[str(wm_dir)] = meta.get("instructions") or []
        instrs = instr_cache[str(wm_dir)]
        ctxs.append(EpisodeCtx(
            index=i, episode_id=eid, wm_dir=str(wm_dir), ep_offset=off, ep_len=n,
            ep_dir=ep_dirs[eid],
            instruction=str(instrs[i]) if i < len(instrs) else "",
            qpos=qpos,
            proprio=_concat_streams(wm_dir, proprio_keys, off, off + n),
            command=_concat_streams(wm_dir, action_keys, off, off + n),
        ))
    return ctxs, list(cameras)


# ── pair sampling (no sim, no GPU) ─────────────────────────────────────────────
def _delta_parts(p0: np.ndarray, p1: np.ndarray) -> Tuple[float, float, float]:
    """``[||left arm||, ||right arm||, ||grippers||]`` of the 14-D delta.

    The single L2 the filter uses mixes radians (12 joints) with a dimensionless [0,1] gripper
    command (2 dims), so a pure-gripper motion clears the bar as easily as a 5.7-degree shoulder
    rotation. Storing the split lets the threshold be re-litigated without re-rendering anything.
    """
    d = np.abs(p1 - p0)
    if d.shape[0] != 14:  # non-standard layout: report the whole norm as "left" and zero the rest
        return float(np.linalg.norm(d)), 0.0, 0.0
    left, right, grip = d[0:6], d[7:13], d[[6, 13]]
    return float(np.linalg.norm(left)), float(np.linalg.norm(right)), float(np.linalg.norm(grip))


def object_deltas(ctx: EpisodeCtx, s0s: np.ndarray, k: int, free_bodies, object_bodies=None,
                  object_z_max: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Summed object displacement ``s0 -> s0+k`` for every candidate start, plus the body count.

    Vectorized over candidates AND bodies, to stay in keeping with ``valid_starts``: for each free
    body, its per-candidate displacement is masked to 0 when the body is out of the workspace at
    either end (the same start-and-goal rule ``sim_eval.select_object_bodies`` applies -- the sweep
    scene parks 6 of its 9 trash pieces off-scene and lets them drift, and one drifting through low
    z at the goal would otherwise dominate the sum).
    """
    q = ctx.qpos
    bodies = [(n, a) for n, a in free_bodies
              if object_bodies is None or n in set(object_bodies)]
    if object_bodies is not None:
        missing = set(object_bodies) - {n for n, _ in free_bodies}
        if missing:
            raise ValueError(f"object_bodies not in the scene: {sorted(missing)}; "
                             f"scene has {[n for n, _ in free_bodies]}")
    total = np.zeros(len(s0s), np.float64)
    count = np.zeros(len(s0s), np.int64)
    for _name, a in bodies:
        move = np.linalg.norm(q[s0s + k, a:a + 3] - q[s0s, a:a + 3], axis=1)
        if object_z_max is None:
            inside = np.ones(len(s0s), bool)
        else:
            inside = (np.maximum(q[s0s, a + 2], q[s0s + k, a + 2]) <= float(object_z_max))
        total += np.where(inside, move, 0.0)
        count += inside.astype(np.int64)
    return total, count


def valid_starts(ctx: EpisodeCtx, k: int, num_context: int, min_delta: float,
                 min_obj: float = 0.0, free_bodies=None, object_bodies=None,
                 object_z_max: Optional[float] = None
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All ``s0`` in this episode with a goal at ``s0+k`` that passes both movement filters.

    Vectorized over the whole episode -- no rejection loop. ``s0 >= num_context-1`` leaves room for
    the demo context frames stored before the start. ``min_obj`` additionally requires the scene
    OBJECTS to have moved: an arm that swings while every object stays put is a reach, not a
    manipulation, and no proprio threshold separates the two.

    Returns ``(s0s, proprio_deltas, object_deltas, n_objects)`` for the surviving starts.
    """
    lo, n = num_context - 1, ctx.ep_len
    empty = (np.empty(0, np.int64), np.empty(0, np.float32),
             np.empty(0, np.float32), np.empty(0, np.int64))
    if n - k <= lo:
        return empty
    s0s = np.arange(lo, n - k, dtype=np.int64)
    d = np.linalg.norm(ctx.proprio[s0s + k].astype(np.float64) - ctx.proprio[s0s].astype(np.float64), axis=1)
    if free_bodies is not None:
        od, oc = object_deltas(ctx, s0s, k, free_bodies, object_bodies, object_z_max)
    else:
        od, oc = np.zeros(len(s0s)), np.zeros(len(s0s), np.int64)
    keep = d >= min_delta
    if min_obj > 0:
        keep &= od >= min_obj
    return (s0s[keep], d[keep].astype(np.float32),
            od[keep].astype(np.float32), oc[keep].astype(np.int64))


def sample_pairs(ctxs: List[EpisodeCtx], cfg: dict, rng: np.random.Generator
                 ) -> Tuple[List[PairSpec], List[PairSpec], dict]:
    """Stratified draw: an equal quota per episode, topped up from a global pool if any falls short.

    Returns ``(chosen, spare_pool, stats)``. ``spare_pool`` is kept so a pair that blows up in the
    sim can be replaced rather than silently dropped.
    """
    k, num_context = int(cfg["k"]), int(cfg.get("num_context", 2))
    min_delta, num_pairs = float(cfg.get("min_proprio_delta", 0.0)), int(cfg["num_pairs"])
    min_obj = float(cfg.get("min_object_delta", 0.0) or 0.0)
    object_bodies, object_z_max = cfg.get("object_bodies"), cfg.get("object_z_max")
    stratified = str(cfg.get("within_episode", "stratified")) == "stratified"

    # The object filter needs the scene's free-joint qpos addresses, so compile one scene. This is
    # XML parsing only -- no GPU, no stepping -- so --dry-run stays cheap. All episodes in a run
    # share a task (main() asserts the nq/state_size match before writing), so one compile is
    # enough; a mismatch is caught per episode below.
    free_bodies = None
    if min_obj > 0 or object_bodies is not None or object_z_max is not None:
        model = se.compile_scene(ctxs[0].ep_dir / "scene_assembled.xml")
        free_bodies = se.free_body_qposadrs(model)
        for c in ctxs:
            if c.qpos.shape[1] != model.nq:
                raise ValueError(
                    f"{c.episode_id} has nq={c.qpos.shape[1]} but {ctxs[0].episode_id} has "
                    f"nq={model.nq}; the free-body qpos addresses would be wrong. The object "
                    f"filter needs one task per run.")
        print(f"[wm-eval] object filter over {len(free_bodies)} free bodies "
              f"{[n for n, _ in free_bodies]}"
              + (f", object_z_max={object_z_max}" if object_z_max is not None else "")
              + (f", object_bodies={list(object_bodies)}" if object_bodies is not None else ""),
              flush=True)

    E = len(ctxs)
    quota = np.full(E, num_pairs // E, dtype=np.int64)
    if num_pairs % E:
        quota[rng.permutation(E)[: num_pairs % E]] += 1

    def spec(ctx: EpisodeCtx, s0: int, d: float, od: float, oc: int) -> PairSpec:
        return PairSpec(ctx.index, int(s0), int(s0) + k, float(d),
                        _delta_parts(ctx.proprio[s0], ctx.proprio[s0 + k]),
                        obj_delta=float(od), n_objects=int(oc))

    chosen: List[PairSpec] = []
    pool: List[PairSpec] = []
    n_cand = n_pass = 0
    per_ep = []
    for ctx in ctxs:
        s0s, deltas, odeltas, ocounts = valid_starts(
            ctx, k, num_context, min_delta, min_obj, free_bodies, object_bodies, object_z_max)
        total = max(ctx.ep_len - k - (num_context - 1), 0)
        n_cand += total
        n_pass += len(s0s)
        per_ep.append({"episode_id": ctx.episode_id, "candidates": int(total), "passing": int(len(s0s))})
        if len(s0s) == 0:
            print(f"[wm-eval] {ctx.episode_id}: 0 valid starts (k={k}, "
                  f"min_proprio_delta={min_delta}, min_object_delta={min_obj}) -- skipped", flush=True)
            continue
        take = int(min(quota[ctx.index], len(s0s)))
        if stratified:  # one draw per contiguous bin of the sorted valid array -> temporal spread
            edges = np.linspace(0, len(s0s), take + 1).astype(int)
            picks = np.array([rng.integers(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a])
        else:
            picks = rng.choice(len(s0s), size=take, replace=False)
        taken = set(int(p) for p in picks)
        chosen += [spec(ctx, s0s[p], deltas[p], odeltas[p], ocounts[p]) for p in picks]
        pool += [spec(ctx, s0s[j], deltas[j], odeltas[j], ocounts[j])
                 for j in range(len(s0s)) if j not in taken]

    deficit = num_pairs - len(chosen)
    if deficit > 0:
        if deficit > len(pool):
            raise RuntimeError(
                f"only {len(chosen) + len(pool)} pairs available but num_pairs={num_pairs} "
                f"(k={k}, min_proprio_delta={min_delta}, min_object_delta={min_obj}). "
                f"Lower num_pairs or a threshold."
            )
        chosen += [pool[j] for j in rng.choice(len(pool), size=deficit, replace=False)]
    elif deficit < 0:
        chosen = chosen[:num_pairs]

    # Diffusion seeds assigned AFTER selection is final, so adding or removing a pair does not
    # reshuffle every other pair's noise.
    for sp, ss in zip(chosen, np.random.SeedSequence(int(cfg.get("seed", 0))).spawn(len(chosen))):
        sp.noise_seed = int(ss.generate_state(1, dtype=np.uint64)[0] & ((1 << 63) - 1))

    chosen.sort(key=lambda s: (s.ep_index, s.s0))  # episode-major -> one scene reload per episode
    stats = {"candidates": int(n_cand), "passing": int(n_pass),
             "reject_rate": float(1.0 - n_pass / n_cand) if n_cand else 0.0,
             "per_episode": per_ep, "pool_size": len(pool)}
    return chosen, pool, stats


# ── controller wrapper ─────────────────────────────────────────────────────────
class _RecordingController:
    """Transparent proxy: keeps the chunk as SAMPLED (pre gripper clip) and counts ``act`` calls.

    ``sim_eval.rollout`` only logs the post-clip action it fed the sim, and the whole point of this
    dataset is that the policy is queried exactly once per pair -- so both facts are captured here
    rather than assumed.
    """

    def __init__(self, inner) -> None:
        self.inner = inner
        self.last_chunk: Optional[np.ndarray] = None
        self.n_calls = 0

    @property
    def n_history(self) -> int:
        return self.inner.n_history

    def reset(self, goal) -> None:
        self.n_calls = 0
        self.inner.reset(goal)

    def act(self, history) -> np.ndarray:
        self.n_calls += 1
        self.last_chunk = np.asarray(self.inner.act(history), dtype=np.float32)
        return self.last_chunk


# ── one pair ───────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_pair(env, controller: _RecordingController, ctx: EpisodeCtx, spec: PairSpec, *,
             mujoco_cams: List[str], device: torch.device,
             horizon: int, num_context: int, image_size: int, jpeg_quality: int,
             want_video: bool) -> dict:
    """Render the goal + start, sample ONE chunk, execute it open-loop, and collect everything.

    Ordering is load-bearing: every render moves the sim, so the goal state must be captured before
    the context frames overwrite it, and the start state re-set afterwards.
    """
    s0, g = spec.s0, spec.g
    state_size = mujoco.mj_stateSize(env.model, _FULLPHYSICS)

    def full_state() -> np.ndarray:
        buf = np.empty(state_size, dtype=np.float64)
        mujoco.mj_getState(env.model, env.data, buf, _FULLPHYSICS)
        return buf

    # 1) GOAL first -- steps 2-3 move the sim away from it.
    se.set_qpos(env, ctx.qpos[g])
    goal_state, goal_qpos = full_state(), np.asarray(env.data.qpos, np.float64).copy()
    goal_proprio = env.get_state().astype(np.float32).copy()

    # 2) START.
    se.set_qpos(env, ctx.qpos[s0])
    start_state, start_qpos = full_state(), np.asarray(env.data.qpos, np.float64).copy()
    start_proprio = env.get_state().astype(np.float32).copy()

    # 3) Demo context frames s0-num_context+1 .. s0-1 (real recorded frames; the BC never sees them).
    #    Their command is the RECORDED one -- genuinely different from the proprio (up to ~0.5 here),
    #    so a hold-pose proxy would be fabricating data the dataset claims is ground truth.
    ctx_jpegs: List[List[np.ndarray]] = []
    ctx_proprio: List[np.ndarray] = []
    ctx_command: List[np.ndarray] = []
    ctx_qpos: List[np.ndarray] = []
    for f in range(s0 - num_context + 1, s0):
        fi = max(f, 0)
        se.set_qpos(env, ctx.qpos[fi])
        raw = se.render_cameras_raw(env, mujoco_cams)
        ctx_jpegs.append([encode_jpeg(r, image_size, jpeg_quality) for r in raw])
        ctx_proprio.append(env.get_state().astype(np.float32).copy())
        ctx_command.append(ctx.command[fi].astype(np.float32).copy())
        ctx_qpos.append(ctx.qpos[fi].astype(np.float64).copy())

    # 4) One chunk, executed open-loop. n_exec == max_steps == horizon makes rollout call act() once.
    roll_jpegs: List[List[np.ndarray]] = []
    roll_proprio: List[np.ndarray] = []

    def collect(raw: List[np.ndarray], proprio: np.ndarray) -> None:
        # Encode here, not later: buffering 32x3 full-res frames would cost ~88 MB per pair.
        roll_jpegs.append([encode_jpeg(r, image_size, jpeg_quality) for r in raw])
        roll_proprio.append(proprio.astype(np.float32).copy())

    torch.manual_seed(spec.noise_seed)
    torch.cuda.manual_seed_all(spec.noise_seed)
    res = se.rollout(env, controller, ctx.qpos, s0, g,
                     mujoco_cams=mujoco_cams, aes=None, device=device,
                     image_size=image_size, n_exec=horizon, max_steps=horizon,
                     jpeg_quality=jpeg_quality, compute_latent_metric=False, on_step=collect)

    if controller.n_calls != 1:
        raise RuntimeError(f"policy was queried {controller.n_calls} times; this dataset is defined "
                           f"by exactly one open-loop chunk per pair")
    chunk = controller.last_chunk
    if chunk.shape[0] != horizon:
        raise RuntimeError(f"policy returned {chunk.shape[0]} actions, expected {horizon}")
    if len(roll_jpegs) != horizon + 1:
        raise RuntimeError(f"on_step fired {len(roll_jpegs)} times, expected {horizon + 1}")

    # 5) End state -- the sim still holds it, and it is the only state here with a real qvel.
    end_state, end_qpos = full_state(), np.asarray(env.data.qpos, np.float64).copy()
    if not np.isfinite(end_qpos).all():
        raise RuntimeError("sim produced non-finite qpos")

    executed = res["actions"]                       # (H, A) post gripper clip: what MuJoCo received
    goal_jpegs = [encode_jpeg(r, image_size, jpeg_quality) for r in res["goal_images"]]

    # 6) Assemble the T-frame pair.
    jpegs = ctx_jpegs + roll_jpegs                  # (num_context-1) + (H+1) = T
    proprio = np.stack(ctx_proprio + roll_proprio) if ctx_proprio else np.stack(roll_proprio)
    qpos_seq = np.stack(ctx_qpos + [start_qpos] + [r for r in res["qpos"]])
    # command[t] drives t -> t+1. The last row is a pad: T frames have only T-1 transitions.
    command = np.stack(ctx_command + [executed[i] for i in range(horizon)] + [executed[horizon - 1]])
    T = len(jpegs)
    assert proprio.shape[0] == T and qpos_seq.shape[0] == T and command.shape[0] == T

    return {
        "T": T, "jpegs": jpegs, "proprio": proprio, "command": command, "qpos_seq": qpos_seq,
        "actions": chunk, "actions_executed": executed,
        "start_frame_idx": num_context - 1,       # where s0 sits inside the T-frame pair
        # roll_jpegs[0] is the start frame: rollout's record() fires at t=0 before any action.
        "start": {"qpos": start_qpos, "sim_state": start_state, "proprio": start_proprio,
                  "jpegs": roll_jpegs[0]},
        "goal": {"qpos": goal_qpos, "sim_state": goal_state, "proprio": goal_proprio,
                 "jpegs": goal_jpegs},
        "end": {"qpos": end_qpos, "sim_state": end_state,
                "proprio": roll_proprio[-1], "jpegs": None},
        "proprio_dist": np.asarray(res["metrics"]["proprio_dist"], np.float32),
        "rgb_err": np.asarray(res["metrics"]["rgb_err"], np.float32),
        "montage": res["montage_frames"] if want_video else None,
        "metrics": res["metrics"],
    }


# ── extra h5 groups ────────────────────────────────────────────────────────────
class _Extras:
    """The ``pairs/ start/ goal/ end/ scenes/`` groups -- everything the flat per-frame schema cannot
    hold. Created once with the final row count so every dataset is fixed-width."""

    STR = h5py.string_dtype(encoding="utf-8")
    JPEG = h5py.vlen_dtype(np.uint8)

    def __init__(self, f: h5py.File, n: int, horizon: int, T: int, adim: int, pdim: int,
                 nq: int, state_size: int, cameras: List[str], store_scene_xml: bool) -> None:
        self.f, self.n, self.cameras = f, n, list(cameras)
        p = f.create_group("pairs")
        p.create_dataset("actions", (n, horizon, adim), dtype=np.float32)
        p.create_dataset("actions_executed", (n, horizon, adim), dtype=np.float32)
        p.create_dataset("rollout_qpos", (n, T, nq), dtype=np.float64)
        p.create_dataset("proprio_delta", (n,), dtype=np.float32)
        p.create_dataset("proprio_delta_parts", (n, 3), dtype=np.float32)
        p.create_dataset("object_delta", (n,), dtype=np.float32)   # summed, metres
        p.create_dataset("proprio_dist", (n, horizon + 1), dtype=np.float32)
        p.create_dataset("rgb_err", (n, horizon + 1), dtype=np.float32)
        for name in ("s0_local", "g_local", "s0_global", "g_global", "k", "src_ep_offset",
                     "start_frame_idx", "noise_seed", "nq", "nv", "full_state_size", "n_objects"):
            p.create_dataset(name, (n,), dtype=np.int64)
        for name in ("src_episode_id", "src_wm_latents_dir", "scene_xml"):
            p.create_dataset(name, (n,), dtype=self.STR)
        for grp in ("start", "goal", "end"):
            gg = f.create_group(grp)
            gg.create_dataset("qpos", (n, nq), dtype=np.float64)
            gg.create_dataset("sim_state", (n, state_size), dtype=np.float64)
            gg.create_dataset("proprio", (n, pdim), dtype=np.float32)
            if grp != "end":
                imgs = gg.create_group("images")
                for cam in self.cameras:
                    imgs.create_dataset(cam, (n,), dtype=self.JPEG)
        self.scenes = f.create_group("scenes") if store_scene_xml else None
        self._scene_seen = set()

    def write(self, i: int, ctx: EpisodeCtx, spec: PairSpec, out: dict,
              nq: int, nv: int, state_size: int) -> None:
        p = self.f["pairs"]
        p["actions"][i] = out["actions"]
        p["actions_executed"][i] = out["actions_executed"]
        p["rollout_qpos"][i] = out["qpos_seq"]
        p["proprio_delta"][i] = spec.delta
        p["proprio_delta_parts"][i] = spec.delta_parts
        p["object_delta"][i] = spec.obj_delta
        p["n_objects"][i] = spec.n_objects
        p["proprio_dist"][i] = out["proprio_dist"]
        p["rgb_err"][i] = out["rgb_err"]
        p["s0_local"][i], p["g_local"][i] = spec.s0, spec.g
        p["s0_global"][i] = ctx.ep_offset + spec.s0
        p["g_global"][i] = ctx.ep_offset + spec.g
        p["k"][i] = spec.g - spec.s0
        p["src_ep_offset"][i] = ctx.ep_offset
        p["start_frame_idx"][i] = out["start_frame_idx"]
        p["noise_seed"][i] = spec.noise_seed
        p["nq"][i], p["nv"][i], p["full_state_size"][i] = nq, nv, state_size
        p["src_episode_id"][i] = ctx.episode_id
        p["src_wm_latents_dir"][i] = ctx.wm_dir
        p["scene_xml"][i] = str(ctx.ep_dir / "scene_assembled.xml")
        for grp in ("start", "goal", "end"):
            gg, src = self.f[grp], out[grp]
            gg["qpos"][i] = src["qpos"]
            gg["sim_state"][i] = src["sim_state"]
            gg["proprio"][i] = src["proprio"]
            if src["jpegs"] is not None:
                for ci, cam in enumerate(self.cameras):
                    gg[f"images/{cam}"][i] = src["jpegs"][ci]
        if self.scenes is not None and ctx.episode_id not in self._scene_seen:
            self.scenes.create_dataset(
                ctx.episode_id, data=(ctx.ep_dir / "scene_assembled.xml").read_text(), dtype=self.STR)
            self._scene_seen.add(ctx.episode_id)


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Build a world-model evaluation dataset from BC rollouts.")
    ap.add_argument("--config", required=True, type=str)
    ap.add_argument("--limit", type=int, default=None, help="cap num_pairs (smoke tests)")
    ap.add_argument("--bc-checkpoint", default=None, help="override cfg.bc_checkpoint")
    ap.add_argument("--output-dir", default=None, help="override cfg.output_dir")
    ap.add_argument("--k", type=int, default=None, help="override cfg.k")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output dir")
    ap.add_argument("--dry-run", action="store_true",
                    help="sample pairs and print the plan; no sim, no GPU, nothing written")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for key, val in (("bc_checkpoint", args.bc_checkpoint), ("output_dir", args.output_dir),
                     ("k", args.k), ("device", args.device)):
        if val is not None:
            cfg[key] = val
    if args.limit is not None:
        cfg["num_pairs"] = min(int(cfg["num_pairs"]), int(args.limit))

    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(cfg["bc_checkpoint"], map_location="cpu", weights_only=False)
    data_cfg = ckpt.get("config", {}).get("data", {})
    proprio_keys = list(cfg.get("proprio_keys") or data_cfg.get("proprio_keys") or [])
    action_keys = list(cfg.get("action_keys") or data_cfg.get("action_keys") or [])
    if not proprio_keys or not action_keys:
        raise ValueError("proprio_keys/action_keys are in neither the config nor the checkpoint")
    del ckpt

    ctxs, cameras = load_episode_ctx(cfg, proprio_keys, action_keys)
    num_context = int(cfg.get("num_context", 2))
    if num_context < 1:
        raise ValueError("num_context must be >= 1")
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    chosen, pool, stats = sample_pairs(ctxs, cfg, rng)

    print(f"[wm-eval] {len(ctxs)} {cfg.get('split', 'val')!r}-split episodes | "
          f"k={cfg['k']} min_proprio_delta={cfg.get('min_proprio_delta', 0.0)} "
          f"min_object_delta={cfg.get('min_object_delta', 0.0) or 0.0} | "
          f"{stats['passing']}/{stats['candidates']} candidate starts pass "
          f"({100 * (1 - stats['reject_rate']):.1f}%) | drew {len(chosen)} pairs, "
          f"{stats['pool_size']} spare", flush=True)
    if args.dry_run:
        per_ep = np.bincount([s.ep_index for s in chosen], minlength=len(ctxs))
        d = np.array([s.delta for s in chosen])
        print(f"[wm-eval] pairs per episode: min={per_ep.min()} max={per_ep.max()} "
              f"mean={per_ep.mean():.2f}")
        print(f"[wm-eval] proprio_delta: min={d.min():.3f} med={np.median(d):.3f} max={d.max():.3f}")
        o = np.array([s.obj_delta for s in chosen])
        nob = np.array([s.n_objects for s in chosen])
        print(f"[wm-eval] object_delta:  min={o.min():.4f} med={np.median(o):.4f} max={o.max():.4f} m"
              f" | bodies counted per pair {nob.min()}-{nob.max()}")
        for s in chosen[:5]:
            print(f"    ep{s.ep_index:3d} {ctxs[s.ep_index].episode_id[:26]} "
                  f"s0={s.s0:4d} g={s.g:4d} delta={s.delta:.3f} obj={s.obj_delta:.4f}m")
        print("[wm-eval] --dry-run: nothing written")
        return

    policy = load_policy(cfg["bc_checkpoint"], device, expect_obs_mode="image")
    if policy.cameras is not None and list(policy.cameras) != list(cameras):
        raise ValueError(
            f"camera order mismatch: the policy was trained on {list(policy.cameras)} but this data "
            f"serves {list(cameras)}. The view embedding is per-view, so a permutation silently "
            f"feeds every camera through the wrong embedding.")
    if not getattr(policy, "use_goal", True):
        raise ValueError("this policy is not goal-conditioned; a (start, goal) eval set from it "
                         "would be meaningless")
    horizon = int(policy.action_horizon)
    image_size = int(policy.image_size or cfg.get("image_size", 224))
    jq = int(cfg.get("jpeg_quality", 95))
    T = num_context + horizon
    mujoco_cams = [cfg["camera_map"][c] for c in cameras]

    out_dir = Path(cfg["output_dir"])
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out_dir} is not empty; pass --overwrite to replace it")
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    (out_dir / "viz").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, out_dir / Path(args.config).name)

    # Build the env from the first pair's scene so nq / state_size are known before the h5 layout.
    first_ctx = ctxs[chosen[0].ep_index]
    env = se.build_env(se.compile_scene(first_ctx.ep_dir / "scene_assembled.xml"),
                       int(cfg.get("render_height", 480)), int(cfg.get("render_width", 640)))
    nq, nv = int(env.model.nq), int(env.model.nv)
    state_size = int(mujoco.mj_stateSize(env.model, _FULLPHYSICS))
    controller = _RecordingController(BCController(
        policy, None, device, mujoco_cams, image_size=image_size, jpeg_quality=jq,
        num_inference_steps=int(cfg.get("num_inference_steps", 16)), n_exec=horizon))

    tmp_h5 = out_dir / f"{cfg['dataset_name']}.h5.tmp"
    final_h5 = out_dir / f"{cfg['dataset_name']}.h5"
    writer = H5EpisodeWriter(tmp_h5, cameras, image_size, jq)
    extras = _Extras(writer.f, len(chosen), horizon, T, int(policy.action_dim),
                     int(policy.proprio_dim), nq, state_size, cameras,
                     bool(cfg.get("store_scene_xml", True)))

    n_viz = int(cfg.get("num_viz_pairs", 0))
    spare = list(pool)
    rng_sub = np.random.default_rng(int(cfg.get("seed", 0)) + 1)
    failures: List[dict] = []
    written = 0
    cur_ep = -1
    t_start = time.time()
    try:
        for i, spec in enumerate(chosen):
            for attempt in range(4):  # the original, then up to 3 replacements from the spare pool
                ctx = ctxs[spec.ep_index]
                if spec.ep_index != cur_ep:
                    env.reload_from_model(se.compile_scene(ctx.ep_dir / "scene_assembled.xml"))
                    if int(env.model.nq) != nq or int(mujoco.mj_stateSize(env.model, _FULLPHYSICS)) != state_size:
                        raise ValueError(
                            f"{ctx.episode_id} has nq={env.model.nq}/state_size="
                            f"{mujoco.mj_stateSize(env.model, _FULLPHYSICS)} but the file is laid out "
                            f"for nq={nq}/state_size={state_size}. A single run must cover one task.")
                    cur_ep = spec.ep_index
                try:
                    out = run_pair(env, controller, ctx, spec,
                                   mujoco_cams=mujoco_cams, device=device, horizon=horizon,
                                   num_context=num_context, image_size=image_size, jpeg_quality=jq,
                                   want_video=(written < n_viz))
                    break
                except Exception as exc:  # a blown-up sim costs one pair, not the run
                    failures.append({"pair": i, "episode_id": ctx.episode_id, "s0": spec.s0,
                                     "error": repr(exc)})
                    print(f"[wm-eval] pair {i} ({ctx.episode_id[:22]} s0={spec.s0}) failed: {exc!r}",
                          flush=True)
                    if not spare:
                        raise RuntimeError(f"pair {i} failed and the spare pool is empty") from exc
                    j = int(rng_sub.integers(len(spare)))
                    repl = spare.pop(j)
                    repl.noise_seed, repl.substituted_for = spec.noise_seed, i
                    spec = repl
                    cur_ep = -1  # force a scene reload: the replacement may be another episode
            else:
                raise RuntimeError(f"pair {i} failed 4 times; giving up")

            chosen[i] = spec
            blobs = {cam: [fr[ci] for fr in out["jpegs"]] for ci, cam in enumerate(cameras)}
            state = {}
            for keys, arr in ((proprio_keys, out["proprio"]), (action_keys, out["command"])):
                at = 0
                for key in keys:
                    dim = _stream_dim(Path(ctx.wm_dir), key)
                    state[key] = np.ascontiguousarray(arr[:, at:at + dim], dtype=np.float32)
                    at += dim
                if at != arr.shape[1]:
                    raise ValueError(f"stream widths {keys} sum to {at}, vector is {arr.shape[1]} wide")
            writer.write_episode(f"pair_{i:06d}", ctx.instruction,
                                 np.arange(out["T"], dtype=np.int64) * _NS_PER_FRAME, blobs, state)
            extras.write(i, ctx, spec, out, nq, nv, state_size)

            if out["montage"]:
                save_rollout_video(out["montage"], out["metrics"], out_dir / "viz",
                                   fps=int(cfg.get("mp4_fps", 30)), name=f"pair_{i:04d}.mp4")
            written += 1
            if written % 50 == 0 or written == len(chosen):
                el = time.time() - t_start
                print(f"[wm-eval] {written}/{len(chosen)} pairs | {el:.0f}s "
                      f"({el / written:.2f}s/pair)", flush=True)

        writer.finalize({
            "image_size": image_size, "jpeg_quality": jq, "cameras": cameras,
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "git_sha": git_sha(), "source": "sim.make_eval_set",
            "bc_checkpoint": str(cfg["bc_checkpoint"]), "mixture_config": str(cfg["mixture_config"]),
            "split": str(cfg.get("split", "val")), "rerendered_root": str(cfg["rerendered_root"]),
            "camera_map": json.dumps(cfg["camera_map"]), "policy_cameras": list(cameras),
            "mujoco_cams": mujoco_cams,
            "render_height": int(cfg.get("render_height", 480)),
            "render_width": int(cfg.get("render_width", 640)),
            "k": int(cfg["k"]), "min_proprio_delta": float(cfg.get("min_proprio_delta", 0.0)),
            "min_object_delta": float(cfg.get("min_object_delta", 0.0) or 0.0),
            "object_z_max": (float(cfg["object_z_max"]) if cfg.get("object_z_max") is not None
                             else float("nan")),
            "object_bodies": json.dumps(cfg.get("object_bodies")),
            "num_context": num_context, "action_horizon": horizon,
            "num_inference_steps": int(cfg.get("num_inference_steps", 16)),
            "n_pairs": written, "frames_per_pair": T, "nq": nq, "nv": nv,
            "mj_state_size": state_size, "seed": int(cfg.get("seed", 0)),
            "proprio_keys": list(proprio_keys), "action_keys": list(action_keys),
            "gripper_indices": list(int(x) for x in env._gripper_indices),
            "xdof_sim_root": str(Path(se.xdof_sim.__file__).resolve().parent),
            # Two caveats made machine-readable rather than buried in a docstring:
            "last_action_is_padding": True,          # command[T-1] repeats command[T-2]
            "qvel_is_zero_at_start_and_goal": True,  # set_qpos zeroes velocity; only end/ is dynamic
        })
    except BaseException:
        writer.f.close()
        raise
    os.replace(tmp_h5, final_h5)

    elapsed = time.time() - t_start
    summary = {
        "n_pairs": written, "frames_per_pair": T, "action_horizon": horizon,
        "k": int(cfg["k"]), "min_proprio_delta": float(cfg.get("min_proprio_delta", 0.0)),
        "min_object_delta": float(cfg.get("min_object_delta", 0.0) or 0.0),
        "object_z_max": cfg.get("object_z_max"), "object_bodies": cfg.get("object_bodies"),
        "num_context": num_context, "seed": int(cfg.get("seed", 0)),
        "sampling": stats, "failures": failures,
        "substitutions": [{"pair": i, "replaced_pair": s.substituted_for,
                           "episode_id": ctxs[s.ep_index].episode_id, "s0": s.s0}
                          for i, s in enumerate(chosen[:written]) if s.substituted_for is not None],
        "elapsed_s": round(elapsed, 1), "seconds_per_pair": round(elapsed / max(written, 1), 3),
        "h5_bytes": final_h5.stat().st_size,
    }
    (out_dir / "pairs.json").write_text(json.dumps(summary, indent=2))
    print(f"[wm-eval] wrote {written} pairs x {T} frames -> {final_h5} "
          f"({final_h5.stat().st_size / 1e6:.0f} MB) in {elapsed / 60:.1f} min", flush=True)
    if failures:
        print(f"[wm-eval] {len(failures)} pair(s) failed and were replaced; see pairs.json", flush=True)


if __name__ == "__main__":
    main()
