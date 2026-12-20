#!/usr/bin/env python3
"""Collect NEW world-model training data by rolling the BC policy toward random cross-dataset goals.

For each collected "episode": reset the MuJoCo sim to a train episode's ``qpos[0]`` (a real reset
state, with that episode's randomized mug pose), then have the goal-conditioned BC policy chase a
SEQUENCE of random goals sampled uniformly across ALL train frames of the whole dataset (switching
every ``max_control_steps``; the sim runs continuously). Each step's rendered cameras + executed
command + proprio are written directly into an HDF5 file in the exact schema ``mcap_to_hdf5.py``
produces (skipping the mcap stage), so the existing ``data_prep/preprocess_latents.py`` can encode it
into WM latents unchanged.

The GWM is a goal-agnostic dynamics model, so trajectories need not reach their goals — cross-dataset
goals are intentionally out-of-distribution for the BC policy, yielding diverse exploratory motion
that broadens state-action coverage for the world model.

Episodes are collected by ``num_workers`` threads in parallel (``--num-workers`` to override). Most
of a control step is camera rendering, JPEG encoding and physics, all of which run in C with the GIL
released, so threads (not processes) are enough to overlap them and the policy / DC-AEs / reward
model stay in a single GPU-resident copy shared by every worker. Each worker owns one MuJoCo env for
its lifetime: the renderer's EGL context is bound to the thread that creates it, so an env must be
built *and* used on one thread (see ``_GL_LOCK``).

Policy inference is the one part that does not overlap — CUDA serializes it and the launches hold
the GIL — so it goes through :class:`_BatchedSampler`, which runs the workers' pending ``act`` calls
as one batched GPU call. Two more costs that looked like rendering turned out not to be: the sRGB
LUT was most of ``render_cameras_raw`` (fixed there, in ``sim_eval``), and ``find_episode_dir``
re-walked the whole rerendered tree once per episode (replaced by ``_EpisodeIndex``).

Measured on one RTX 5090, 12 episodes x 300 steps: 55 fps before, 71 fps single-threaded after the
LUT and index fixes, 163 fps at 6 workers — 3.0x end to end. Throughput peaks at 6 workers and falls
off past 8, as EGL contention and the GIL start to cost more than the extra overlap buys.

Each episode draws its reset state and its goal sequence from its own ``seed``-derived RNG stream,
so *which* state episode ``i`` starts from and which goals it chases do not depend on the worker
count. Frame-level bytes still differ run to run, exactly as before: the policy's denoising noise
comes from the global torch RNG, which this script has never seeded. What does change with threads
is the *order* episodes land in the HDF5 — ``episode_ids``/``ep_offset`` record the layout, so
consumers (``preprocess_latents``, the AE-pair dataset) are unaffected.

    MUJOCO_GL=egl python -m sim.collect_auto_play --config configs/auto_play/mug_iap_h2.yaml
    # then: python -m data_prep.preprocess_latents --config configs/preprocess/auto_mug_1h.yaml
"""

from __future__ import annotations

import argparse
import datetime
import os
import queue
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import yaml
from PIL import Image

from world_model import ae_io
from sim import sim_eval as se
from sim.controllers import BCController
from sim.eval_common import save_montage
from planning.loaders import load_reward
from policy.load import load_policy
from sim.h5_writer import ACTION_KEYS, PROPRIO_KEYS, H5EpisodeWriter
from sim.h5_writer import encode_jpeg as _encode_jpeg
from sim.h5_writer import git_sha as _git_sha

# The 4 state streams the WM training config selects, and the HDF5 writer that lays them out in
# the ``mcap_to_hdf5`` schema, both live in ``sim.h5_writer`` so ``sim.make_eval_set`` can reuse
# them without importing this module's world-model dependencies.
_PROPRIO_KEYS = PROPRIO_KEYS
_ACTION_KEYS = ACTION_KEYS

# Serializes MuJoCo renderer construction/teardown (``build_env`` / ``reload_from_model``), which
# creates and destroys an EGL context against the process-wide ``mujoco.egl.EGL_DISPLAY``. Rendering
# itself stays unlocked — that is the part worth overlapping.
_GL_LOCK = threading.Lock()


# ── episode directory index ──────────────────────────────────────────────────────────────────
class _EpisodeIndex:
    """``episode_id`` -> rerendered episode dir, from ONE filesystem walk.

    ``sim_eval.find_episode_dir`` rglobs ``rerendered_root`` on every call (~1.3 s against the
    rerendered tree), which the per-episode loop pays over and over — 20% of a short episode's wall
    time, spent re-walking the same directories. One walk costs about ten of those and then serves
    every lookup for free. Built up front (before the workers start), so it needs no lock and no
    worker is charged for it."""

    def __init__(self, rerendered_root) -> None:
        self.root = Path(rerendered_root)
        t0 = time.perf_counter()
        self._index: Dict[str, Path] = {}
        for mcap in self.root.rglob("sim_state.mcap"):
            d = mcap.parent
            if (d / "scene_assembled.xml").exists():
                self._index.setdefault(d.name, d)
        print(f"[collect] indexed {len(self._index)} rerendered episode dirs under {self.root} "
              f"in {time.perf_counter() - t0:.1f}s", flush=True)

    def find(self, episode_id: str) -> Path:
        try:
            return self._index[episode_id]
        except KeyError:
            raise FileNotFoundError(
                f"No rerendered episode dir named {episode_id!r} under {self.root}") from None


# ── batched policy inference ─────────────────────────────────────────────────────────────────
class _Request:
    """One worker's pending ``act``: conditioning in, an action chunk out, an Event to wake it."""

    __slots__ = ("obs", "proprio", "goal_lat", "goal_proprio", "done", "result", "error")

    def __init__(self, obs, proprio, goal_lat, goal_proprio) -> None:
        self.obs, self.proprio = obs, proprio
        self.goal_lat, self.goal_proprio = goal_lat, goal_proprio
        self.done = threading.Event()
        self.result = None
        self.error = None


class _BatchedSampler:
    """Runs every worker's observation-encode + action-sample as ONE batched GPU call.

    This is the only part of a control step that does not overlap across threads: CUDA serializes
    the workers' kernels and the launches themselves hold the GIL, so ``controller.act`` measured
    0.95x across 4 threads where render / JPEG / physics got 3.4-6x. Batching turns that
    serialization into a win instead — the denoiser is latency-bound at batch 1, so B=8 costs about
    what B=1 does (39 ms vs 34 ms measured) and the per-item cost of encode+sample falls ~2.2x at
    B=4.

    Workers submit and block; this server thread takes whatever is *already* queued and runs it as
    one batch. There is deliberately no collection window: when inference is the bottleneck the
    requests pile up during the previous batch and batches form for free, and when it is not, a
    lone worker is never made to wait for company.

    Batching matches per-worker calls to within TF32 convolution rounding — on real frames it moves
    the emitted action by ~1e-4 rad, against a ~1e-2 rad typical change between consecutive steps
    (and the sampler's own unseeded noise moves it far more)."""

    def __init__(self, policy, aes, device, obs_mode: str, num_inference_steps: int,
                 max_batch: int) -> None:
        self.policy, self.aes, self.device = policy, aes, device
        self.obs_mode = obs_mode
        self.steps = int(num_inference_steps)
        self.max_batch = max(1, int(max_batch))
        self._q: "queue.Queue[_Request]" = queue.Queue()
        self._stop = threading.Event()
        self.n_calls = self.n_items = 0  # batch occupancy, reported at the end of the run
        self._thread = threading.Thread(target=self._serve, name="bc-sampler", daemon=True)
        self._thread.start()

    def submit(self, obs, proprio, goal_lat, goal_proprio) -> np.ndarray:
        """Called from a worker thread; blocks until this request's row comes back."""
        r = _Request(obs, proprio, goal_lat, goal_proprio)
        self._q.put(r)
        r.done.wait()
        if r.error is not None:
            raise r.error
        return r.result

    def _serve(self) -> None:
        while True:
            try:
                batch = [self._q.get(timeout=0.2)]
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            while len(batch) < self.max_batch:  # take everything already waiting, then go
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break
            try:
                self._run(batch)
            except BaseException as exc:  # never strand a blocked worker on a failed batch
                for r in batch:
                    if r.result is None:
                        r.error = exc
            finally:
                self.n_calls += 1
                self.n_items += len(batch)
                for r in batch:
                    r.done.set()

    @torch.no_grad()
    def _run(self, batch: List[_Request]) -> None:
        x = torch.stack([r.obs for r in batch]).to(self.device)  # (B,V,3,S,S) uint8
        if self.obs_mode == "image":
            cur = x  # an image policy consumes the frames directly
        else:
            xf = x.float().div_(255.0)  # exactly torchvision ``to_tensor``, the training scale
            cur = torch.stack([ae_io.encode_latents(self.aes[v], xf[:, v])
                               for v in range(xf.shape[1])], dim=1)  # (B,V,C,h,w)
        def stack(attr):  # goals/proprio are absent for an unconditional or proprio-free policy
            vals = [getattr(r, attr) for r in batch]
            return None if vals[0] is None else torch.cat(vals, dim=0)
        chunks = self.policy.sample(cur, stack("proprio"), stack("goal_lat"), stack("goal_proprio"),
                                    num_inference_steps=self.steps).cpu().numpy()
        for i, r in enumerate(batch):
            r.result = chunks[i]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10.0)


class _BatchedBCController(BCController):
    """``BCController`` with the GPU half of ``act`` handed to a shared :class:`_BatchedSampler`.

    The CPU half stays here in the calling worker thread, where it parallelizes: reproducing the
    training pixels is a PIL resize + JPEG round-trip, and PIL releases the GIL."""

    def __init__(self, *args, sampler: _BatchedSampler, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sampler = sampler

    @torch.no_grad()
    def act(self, history) -> np.ndarray:
        # uint8 (V,3,S,S) serves both observation modes: it IS the image-mode observation, and it is
        # ``to_tensor``'s input in latent mode, so the server converts and AE-encodes it in batch.
        # Sending uint8 also makes the host->device copy 4x smaller than sending floats.
        obs = torch.from_numpy(se.preprocess_images(history[-1]["raw"], self.image_size,
                                                    self.jpeg_quality))
        return self.sampler.submit(obs, self._proprio(history), self.goal_lat, self.goal_proprio)


# ── goal pool (random cross-dataset goals from the preprocessed latents; no re-rendering) ────────
class GoalPool:
    """Samples random goals and serves each goal's (latent, proprio) directly from the preprocessed
    ``<wm_dir>/latents|state`` files (byte-identical to what the BC policy trained on — see the plan's
    exploration notes). ``sample(rng)`` draws across all train frames of the whole dataset;
    ``sample(rng, entry=reset_ep)`` restricts to a single episode's own frames.

    Shared by every worker: the memmaps are opened once under ``_lock`` and then read concurrently
    (numpy memmap reads are independent), so the goal pool costs one set of file handles per run."""

    def __init__(self, train_eps: List[dict], cameras: List[str], device: torch.device) -> None:
        self.entries = train_eps  # each {wm_latents_dir, ep_offset, ep_len, ...}
        self.cameras = cameras
        self.device = device
        self._cache: Dict[str, dict] = {}
        self._lock = threading.Lock()

    def _dir(self, wm_dir: str) -> dict:
        with self._lock:
            if wm_dir not in self._cache:
                root = Path(wm_dir)
                self._cache[wm_dir] = {
                    "lat": [np.load(root / "latents" / f"{c}.npy", mmap_mode="r") for c in self.cameras],
                    "left": np.load(root / "state" / "left_arm_proprio.npy", mmap_mode="r"),
                    "right": np.load(root / "state" / "right_arm_proprio.npy", mmap_mode="r"),
                }
            return self._cache[wm_dir]

    def sample(self, rng: np.random.Generator, entry: dict = None) -> dict:
        e = entry if entry is not None else self.entries[int(rng.integers(len(self.entries)))]
        g = int(e["ep_offset"]) + int(rng.integers(int(e["ep_len"])))
        d = self._dir(e["wm_latents_dir"])
        lat = np.stack([np.asarray(m[g]) for m in d["lat"]], axis=0)  # (V,C,h,w)
        prop = np.concatenate([np.asarray(d["left"][g]), np.asarray(d["right"][g])])  # (14,)
        return {"lat": torch.from_numpy(lat)[None].to(self.device),          # (1,V,C,h,w)
                "proprio": torch.from_numpy(prop.astype(np.float32))[None].to(self.device)}  # (1,14)


class GoalSelector:
    """Chooses the next goal for the BC policy, respecting ``goal_scope`` for the candidate pool.
      - ``strategy="random"``: a single uniform draw.
      - ``strategy="reward"``: sample ``num_candidates`` candidates, score each with a temporal-
        proximity reward model against the CURRENT observation, and pick the candidate whose reward
        is closest to ``target_reward`` (e.g. 0.05 ≈ a moderately-distant-but-reachable goal)."""

    def __init__(self, goal_pool: GoalPool, goal_scope: str, aes, device, *, reward_model=None,
                 num_candidates: int = 100, target_reward: float = 0.05) -> None:
        self.pool = goal_pool
        self.goal_scope = goal_scope
        self.aes = aes
        self.device = device
        self.reward_model = reward_model
        self.K = int(num_candidates)
        self.target = float(target_reward)
        self.last_chosen = float("nan")  # reward of the most recent selection (for logging/tuning)

    @torch.no_grad()
    def next_goal(self, rng: np.random.Generator, reset_entry: dict, cur_obs: dict) -> dict:
        entry = reset_entry if self.goal_scope == "episode" else None
        if self.reward_model is None:  # random strategy
            return self.pool.sample(rng, entry)
        cands = [self.pool.sample(rng, entry) for _ in range(self.K)]
        cand_lat = torch.cat([c["lat"] for c in cands], dim=0)       # (K,V,C,h,w)
        cand_prop = torch.cat([c["proprio"] for c in cands], dim=0)  # (K,14)
        cur_lat = se.encode_obs(cur_obs["raw"], self.aes, self.device).unsqueeze(0)  # (1,V,C,h,w)
        cur_prop = torch.from_numpy(np.asarray(cur_obs["proprio"], np.float32))[None].to(self.device)
        rew = self.reward_model.predict_reward(
            cur_lat.expand(self.K, *cur_lat.shape[1:]).contiguous(), cand_lat,
            cur_prop.expand(self.K, -1).contiguous(), cand_prop)  # (K,)
        j = int(torch.argmin((rew - self.target).abs()))
        self.last_chosen = float(rew[j])
        return cands[j]


class NoGoalSelector:
    """For an unconditional (``use_goal=False``) BC policy: supplies a null goal each time, so the
    controller runs with no goal conditioning. Mirrors the GoalSelector interface used by the loops."""

    reward_model = None
    last_chosen = float("nan")

    def next_goal(self, rng, reset_entry, cur_obs) -> dict:
        return {"lat": None, "proprio": None}


def _drain_mp4s(pool: ThreadPoolExecutor, jobs: List) -> None:
    """Wait out the background mp4 encodes and surface any that failed (a missing video should not
    take the run's data down with it, but it should not pass silently either)."""
    for f in jobs:
        try:
            f.result()
        except Exception as exc:
            print(f"[collect] WARNING: montage mp4 failed: {exc!r}", flush=True)
    pool.shutdown(wait=True)


def _cam_row(cur_raw: List[np.ndarray], max_width: int = 1080) -> np.ndarray:
    """Concatenate the rollout cameras horizontally (no goal row) + downscale — the no-goal mp4 frame."""
    m = np.concatenate(cur_raw, axis=1)
    if m.shape[1] > max_width:
        h = int(round(m.shape[0] * max_width / m.shape[1]))
        m = np.asarray(Image.fromarray(m).resize((max_width, h), Image.BILINEAR))
    return m


def _decode_goal_raw(aes, goal_lat: torch.Tensor, render_h: int, render_w: int) -> List[np.ndarray]:
    """Decode a goal's per-camera latent ``(1,V,C,h,w)`` -> a list of sRGB ``(render_h,render_w,3)``
    uint8 images (one per camera), for the viz montage's goal row."""
    raws = []
    for ci, ae in enumerate(aes):
        img01 = ae_io.decode_latents(ae, goal_lat[0, ci])  # (3,Hs,Ws) in [0,1]
        arr = (img01.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        raws.append(np.asarray(Image.fromarray(arr).resize((render_w, render_h), Image.BILINEAR)))
    return raws


# ── one collected episode ────────────────────────────────────────────────────────────────────
@torch.no_grad()
def collect_episode(env, controller, selector: "GoalSelector", rng, reset_entry: dict, n_goals: int,
                    cameras_train: List[str], mujoco_cams: List[str],
                    *, n_exec: int, max_control_steps: int, image_size: int, jpeg_quality: int,
                    aes=None, render_hw=None, capture: bool = False, ep_label: str = "") -> dict:
    """Roll the BC policy toward ``n_goals`` goals in turn (sim runs continuously across goals). Each
    goal is chosen by ``selector`` against the CURRENT observation at the moment of switching. Records,
    per control step, the WM-aligned (obs[t], proprio[t], command[t]) where command[t] is the action
    that drives t->t+1. When ``capture``, also builds a montage frame per step (rollout cameras over
    the decoded current-goal cameras) for an mp4."""
    grip = list(env._gripper_indices)
    history = deque([{"raw": se.render_cameras_raw(env, mujoco_cams),
                      "proprio": env.get_state().astype(np.float32)}],
                    maxlen=int(getattr(controller, "n_history", 1)))
    jpeg_blobs: Dict[str, List[np.ndarray]] = {c: [] for c in cameras_train}
    state: Dict[str, List[np.ndarray]] = {k: [] for k in _PROPRIO_KEYS + _ACTION_KEYS}
    timestamps: List[int] = []
    montage_frames: List[np.ndarray] = []
    t = 0
    for gi in range(n_goals):
        gd = selector.next_goal(rng, reset_entry, history[-1])  # chosen vs the current state
        controller.reset({"lat": gd["lat"], "proprio": gd["proprio"]})
        no_goal = gd["lat"] is None
        rew_str = f" reward {selector.last_chosen:.3f}" if selector.reward_model is not None else ""
        seg = "segment" if no_goal else "goal"
        print(f"[collect]   {ep_label} {seg} {gi+1}/{n_goals}{rew_str} | step {t}/{n_goals*max_control_steps}",
              flush=True)
        goal_raw = _decode_goal_raw(aes, gd["lat"], *render_hw) if (capture and not no_goal) else None
        produced = 0
        while produced < max_control_steps:
            chunk = np.asarray(controller.act(list(history)), dtype=np.float32)  # (H_a, 14), uses current obs
            for i in range(min(n_exec, max_control_steps - produced, len(chunk))):
                cur = history[-1]  # obs[t] / proprio[t]: the state BEFORE this action
                action = chunk[i].copy()
                for gj in grip:
                    action[gj] = float(np.clip(action[gj], 0.0, 1.0))
                for ci, c in enumerate(cameras_train):
                    jpeg_blobs[c].append(_encode_jpeg(cur["raw"][ci], image_size, jpeg_quality))
                p = cur["proprio"]
                state["left_arm_proprio"].append(p[0:7])
                state["right_arm_proprio"].append(p[7:14])
                state["left_command_state"].append(action[0:7])
                state["right_command_state"].append(action[7:14])
                timestamps.append(t * 33_333_333)  # 30 Hz, ns (monotonic; unused unless max_dt_ratio)
                if capture:  # rollout cameras, over the decoded current goal (bottom) when goal-conditioned
                    montage_frames.append(_cam_row(cur["raw"]) if no_goal
                                          else se._montage(cur["raw"], goal_raw))
                env._step_single(action)
                history.append({"raw": se.render_cameras_raw(env, mujoco_cams),
                                "proprio": env.get_state().astype(np.float32)})
                t += 1
                produced += 1
    return {
        "timestamps": np.asarray(timestamps, dtype=np.int64),
        "jpeg_blobs": jpeg_blobs,
        "state": {k: np.stack(v).astype(np.float32) for k, v in state.items()},
        "montage_frames": montage_frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect WM training data via random goal-reaching.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--limit", type=int, default=None, help="cap num_episodes (testing)")
    parser.add_argument("--bc-checkpoint", default=None, help="override cfg.bc_checkpoint")
    parser.add_argument("--task-name", default=None, help="override cfg.task_name (output dir + h5 name)")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="collection threads (default cfg.num_workers, else 6); 1 = serial")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.bc_checkpoint:
        cfg["bc_checkpoint"] = args.bc_checkpoint
    if args.task_name:
        cfg["task_name"] = args.task_name
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(cfg.get("seed", 0))
    num_episodes = int(args.limit or cfg["num_episodes"])
    num_workers = int(args.num_workers or cfg.get("num_workers", 6))
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")
    num_workers = min(num_workers, num_episodes)
    H, W = int(cfg["render_height"]), int(cfg["render_width"])
    image_size, jq = int(cfg.get("image_size", 224)), int(cfg.get("jpeg_quality", 95))

    # A goal-conditioned policy is fed STORED latents as its goal, so it must be latent-mode; an
    # unconditional policy uses no goal and so may be image-mode (e.g. a resnet18 backbone).
    policy = load_policy(cfg["bc_checkpoint"], device)
    obs_mode = getattr(policy, "obs_mode", "latent")
    if getattr(policy, "use_goal", True) and obs_mode != "latent":
        raise ValueError("a goal-conditioned image-observation policy is not supported here: the goal "
                         "pool supplies DC-AE latents, which an image policy cannot consume.")
    train_eps, ae_spec, cameras = se.select_episodes(cfg["mixture_config"], "train")
    mujoco_cams = [cfg["camera_map"][c] for c in cameras]
    aes = []
    if obs_mode == "latent":  # only a latent policy needs the AEs to encode each render
        uniq = {ck: ae_io.load_ae(ck, device) for ck in set(ae_spec[c] for c in cameras)}
        aes = [uniq[ae_spec[c]] for c in cameras]
    # Each worker gets its OWN controller and selector — both hold per-rollout state (the current
    # goal latents; the last chosen reward) — wrapping the ONE shared policy / AE / reward-model copy
    # on the GPU, which only ever gets read (no module state is mutated by a forward pass).
    # With several workers the GPU half of ``act`` goes through one batching server (inference is the
    # step's only non-overlapping part); a single worker keeps the plain, hop-free path.
    sampler = None if num_workers == 1 else _BatchedSampler(
        policy, aes, device, obs_mode, int(cfg["num_inference_steps"]), max_batch=num_workers)

    def new_controller() -> BCController:
        kw = dict(image_size=image_size, jpeg_quality=jq,
                  num_inference_steps=int(cfg["num_inference_steps"]))
        if sampler is None:
            return BCController(policy, aes, device, mujoco_cams, **kw)
        return _BatchedBCController(policy, aes, device, mujoco_cams, sampler=sampler, **kw)

    # An unconditional (use_goal=False) policy needs no goals at all -> NoGoalSelector. Otherwise the
    # goal_strategy (random / reward) drives which goal is chased.
    if not getattr(policy, "use_goal", True):
        new_selector = NoGoalSelector
        strat_str = "no_goal (unconditional policy)"
    else:
        goal_pool = GoalPool(train_eps, cameras, device)
        goal_scope = str(cfg.get("goal_scope", "dataset"))  # "dataset" (cross-episode) | "episode" (within reset ep)
        if goal_scope not in ("dataset", "episode"):
            raise ValueError(f"goal_scope must be 'dataset' or 'episode', got {goal_scope!r}")
        goal_strategy = str(cfg.get("goal_strategy", "random"))  # "random" | "reward" (proximity-model selection)
        if goal_strategy not in ("random", "reward"):
            raise ValueError(f"goal_strategy must be 'random' or 'reward', got {goal_strategy!r}")
        reward_model = load_reward(cfg["reward_checkpoint"], device) if goal_strategy == "reward" else None
        num_candidates, target_reward = int(cfg.get("num_candidates", 100)), float(cfg.get("target_reward", 0.05))

        def new_selector() -> GoalSelector:
            return GoalSelector(goal_pool, goal_scope, aes, device, reward_model=reward_model,
                                num_candidates=num_candidates, target_reward=target_reward)

        strat_str = f"{goal_strategy}/{goal_scope}" + (
            f"(closest to {target_reward} of {num_candidates} candidates)" if goal_strategy == "reward" else "")
    print(f"[collect] {len(train_eps)} train episodes | cameras {cameras} | {num_episodes} episodes "
          f"x {cfg['n_goals']} goals x {cfg['max_control_steps']} steps | strategy={strat_str} "
          f"| {num_workers} worker thread(s)", flush=True)

    # Everything for this run lives under <dst_root>/<task_name>/: the h5, the mp4s, and a config copy.
    out_dir = Path(cfg["dst_root"]) / cfg["task_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, out_dir / Path(args.config).name)
    dst_h5 = out_dir / f"{cfg['task_name']}.h5"
    writer = H5EpisodeWriter(dst_h5, cameras, image_size, jq)
    num_viz = int(cfg.get("num_viz_episodes", 3))  # save an mp4 for the first N collected episodes
    ep_index = _EpisodeIndex(cfg["rerendered_root"])

    # ffmpeg-encoding a viz episode takes seconds and nothing waits on it, so it runs on its own
    # thread rather than stalling a collection worker that could be on its next episode.
    mp4_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mp4")
    mp4_jobs = []

    pending: "queue.Queue[int]" = queue.Queue()
    for i in range(num_episodes):
        pending.put(i)
    writer_lock = threading.Lock()  # h5py is not thread-safe: append one episode at a time
    stop = threading.Event()        # set on Ctrl-C / a fatal worker error, to drain the queue early
    written = 0                     # guarded by writer_lock
    t_start = time.perf_counter()

    def run_worker(wid: int) -> None:
        """One collection thread: owns a MuJoCo env for its lifetime and drains ``pending``.

        The env (and the EGL context its renderer creates) never leaves this thread — building it
        here rather than in ``main`` is what makes concurrent rendering legal at all."""
        nonlocal written
        env = None
        controller, selector = new_controller(), new_selector()
        try:
            while not stop.is_set():
                try:
                    i = pending.get_nowait()
                except queue.Empty:
                    return
                t_ep = time.perf_counter()
                # Episode i owns an independent rng stream, so its reset state and goal sequence
                # do not depend on how many workers ran or on the order they finished in.
                rng = np.random.default_rng([seed, i])
                reset_ep = train_eps[int(rng.integers(len(train_eps)))]
                capture = i < num_viz  # first N episodes BY INDEX (worker-count independent)
                try:
                    ep_dir = ep_index.find(reset_ep["episode_id"])
                    qpos = se.load_episode_qpos(ep_dir)
                    model = se.compile_scene(ep_dir / "scene_assembled.xml")  # CPU only, no GL
                    with _GL_LOCK:  # renderer (re)construction touches the shared EGL display
                        if env is None:
                            env = se.build_env(model, H, W)
                        else:
                            env.reload_from_model(model)
                    se.set_qpos(env, qpos[0])  # true reset state
                    streams = collect_episode(
                        env, controller, selector, rng, reset_ep, int(cfg["n_goals"]), cameras, mujoco_cams,
                        n_exec=int(cfg["n_exec"]), max_control_steps=int(cfg["max_control_steps"]),
                        image_size=image_size, jpeg_quality=jq,
                        aes=aes, render_hw=(H, W), capture=capture,
                        ep_label=f"[w{wid} {i+1}/{num_episodes}]")
                    frames = streams.pop("montage_frames")
                    with writer_lock:
                        writer.write_episode(episode_id=f"collected_{i:06d}", instruction="", **streams)
                        written += 1
                        n_frames, n_written = writer.n_frames, written
                    if capture and frames:  # rollout cameras (top) over decoded current goal (bottom)
                        mp4_jobs.append(mp4_pool.submit(
                            save_montage, frames, out_dir, fps=int(cfg.get("mp4_fps", 30)),
                            name=f"collected_{i:02d}.mp4"))
                    dt = time.perf_counter() - t_ep
                    elapsed = time.perf_counter() - t_start
                    rew_str = (f" | last goal reward {selector.last_chosen:.3f}"
                               if selector.reward_model is not None else "")
                    print(f"[collect] [w{wid} {i+1}/{num_episodes}] reset={reset_ep['episode_id'][:18]} "
                          f"T={streams['timestamps'].shape[0]}{' +mp4' if capture and frames else ''} "
                          f"| {dt:.1f}s ({streams['timestamps'].shape[0]/dt:.1f} fps) "
                          f"| {n_written} eps / {n_frames} frames in {elapsed:.0f}s "
                          f"({n_frames/max(elapsed,1e-9):.1f} fps agg){rew_str}", flush=True)
                except Exception as exc:  # drop just this episode (e.g. sim instability)
                    print(f"[collect] [w{wid} {i+1}/{num_episodes}] ERROR {exc!r} — skipping episode "
                          f"({time.perf_counter()-t_ep:.1f}s)", flush=True)
        finally:
            # Close the renderer on its OWNING thread; leaving it to the GC would run the EGL
            # teardown from whichever thread happens to collect it, which EGL rejects.
            if env is not None:
                with _GL_LOCK:
                    try:
                        env._close_camera_backend()
                    except Exception:
                        pass

    workers = [threading.Thread(target=run_worker, args=(w,), name=f"collect-{w}", daemon=True)
               for w in range(num_workers)]
    try:
        for t in workers:
            t.start()
        for t in workers:
            t.join()
        _drain_mp4s(mp4_pool, mp4_jobs)
        writer.finalize({"image_size": image_size, "jpeg_quality": jq, "cameras": cameras,
                         "created_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
                         "git_sha": _git_sha(),
                         "source": "sim.collect_auto_play", "bc_checkpoint": cfg["bc_checkpoint"]})
    except BaseException:
        # Stop handing out work and let each worker finish the episode it is mid-way through, so the
        # h5 is released by a writer that is not part-way into an append. That can take one episode's
        # worth of time, hence the notice.
        stop.set()
        print(f"[collect] interrupted — waiting for {num_workers} worker(s) to finish the episode "
              f"in flight ({written} written so far)", flush=True)
        for t in workers:
            t.join()
        _drain_mp4s(mp4_pool, mp4_jobs)
        try:
            writer.f.close()
        except Exception:
            pass
        raise
    finally:
        if sampler is not None:
            sampler.close()
    total = time.perf_counter() - t_start
    print(f"[collect] wrote {written}/{num_episodes} episodes ({writer.n_frames} frames) -> {dst_h5}\n"
          f"[collect] wall time {total:.0f}s on {num_workers} worker(s) "
          f"({total/max(written,1):.1f}s/episode wall, {writer.n_frames/max(total,1e-9):.1f} fps)\n"
          + (f"[collect] sampler: {sampler.n_calls} batched calls, mean batch "
             f"{sampler.n_items/max(sampler.n_calls,1):.2f}/{num_workers}\n" if sampler else "") +
          f"[collect] next: python -m data_prep.preprocess_latents --config "
          f"configs/preprocess/{cfg['task_name']}.yaml", flush=True)


if __name__ == "__main__":
    main()
