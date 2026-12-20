#!/usr/bin/env python3
"""Reconstruct the full per-frame MuJoCo state (``sim_qpos``) of a dataset written by
``sim.collect_auto_play`` — without recollecting.

The collector's h5 stores robot state and the executed actions but no object state. Since MuJoCo is
deterministic, the object trajectories can be recovered exactly by replaying the RECORDED actions
from each episode's reset state:

  1. Reset identification. The collector gives episode ``i`` its own rng stream,
     ``np.random.default_rng([seed, i])``, whose FIRST draw picks the reset episode from the train
     split of ``mixture_config``. ``i`` is parsed from the h5 ``episode_id`` (``collected_{i:06d}``)
     and ``seed``/``mixture_config`` come from the config copy the collector saves next to the h5.
  2. Replay. Rebuild that episode's scene, ``set_qpos`` to its ``qpos[0]``, then for each frame
     record ``qpos`` (frame t = the state BEFORE action t, matching the h5) and step the recorded
     ``*_command_state`` action. Rendering is skipped: it only reads physics state, so the trajectory
     is unchanged, and a renderer-free env runs headless in parallel processes.
  3. Check. The replayed robot proprio is compared with the recorded ``*_arm_proprio`` at every frame.
     They agree exactly when the replay is faithful.

Only the CURRENT collector (per-episode rng streams) is supported. Older datasets drew resets from
one shared rng interleaved with goal sampling, so their resets cannot be re-derived; the proprio
check flags them (an episode whose replay diverges is reported as bad), though a wrong reset that
never perturbs the arm could in principle pass it.

Output: ``<dataset_dir>/<task_name>.sim_qpos.h5`` with ``sim_qpos`` ``(N, nq)`` aligned to the
dataset's flat frame axis (same ``ep_len``/``ep_offset``), the source reset episode per episode, and
the per-episode replay error. Free-joint (object) qpos addresses are stored as attrs.

    python -m sim.reconstruct_sim_qpos data/converted_h5/<task_name> [...]
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # file locking is broken on some NFS mounts

import h5py
import mujoco
import numpy as np
import yaml
from mcap.reader import make_reader

from sim import sim_eval as se
from sim.collect_auto_play import _EpisodeIndex

_REPO = Path(__file__).resolve().parents[1]
_ID_RE = re.compile(r"collected_(\d+)")


def _first_qpos(ep_dir: Path) -> np.ndarray:
    """``qpos[0]`` of a rerendered episode — the collector's reset state (first sim_state message)."""
    with open(Path(ep_dir) / "sim_state.mcap", "rb") as f:
        for _schema, _channel, message in make_reader(f).iter_messages():
            return np.asarray(json.loads(message.data)["qpos"], dtype=np.float64)
    raise ValueError(f"{ep_dir}/sim_state.mcap has no messages")


def _free_joints(model: mujoco.MjModel) -> List[tuple]:
    """``[(joint_name, qpos_addr), ...]`` for every free joint (the movable objects)."""
    return [(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}",
             int(model.jnt_qposadr[j]))
            for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]


_ENV = None  # one renderer-free env per worker process, rebound to each episode's scene


def _replay(task: tuple) -> tuple:
    """Replay one episode's recorded actions from its reset state -> ``(i, sim_qpos, max_err, joints)``."""
    global _ENV
    i, ep_dir, actions, rec_prop = task
    model = se.compile_scene(Path(ep_dir) / "scene_assembled.xml")
    if _ENV is None:
        _ENV = se.MuJoCoYAMEnv(config=se.get_i2rt_sim_config(), render_cameras=False)
    _ENV.reload_from_model(model)
    se.set_qpos(_ENV, _first_qpos(Path(ep_dir)))  # exactly the collector's reset
    T = actions.shape[0]
    qpos = np.empty((T, _ENV.model.nq), dtype=np.float64)
    max_err = 0.0
    for t in range(T):
        qpos[t] = _ENV.data.qpos  # frame t = state before action t (same convention as the h5)
        prop = _ENV.get_state().astype(np.float32)
        max_err = max(max_err, float(np.abs(prop - rec_prop[t]).max()))
        _ENV._step_single(actions[t])  # recorded action, already gripper-clipped by the collector
    return i, qpos, max_err, _free_joints(_ENV.model)


def _find_config(dataset_dir: Path, override: Optional[str]) -> Path:
    if override:
        return Path(override)
    cands = sorted(dataset_dir.glob("*.yaml"))
    if len(cands) != 1:
        raise SystemExit(f"expected exactly one config copy (*.yaml) in {dataset_dir}, found "
                         f"{[c.name for c in cands]}; pass --config")
    return cands[0]


_TRAIN_CACHE: dict = {}
_INDEX_CACHE: dict = {}


def reconstruct(dataset: str, args) -> None:
    p = Path(dataset)
    if p.is_dir():
        h5s = [Path(x) for x in glob.glob(str(p / "*.h5")) if not x.endswith(".sim_qpos.h5")]
        if len(h5s) != 1:
            raise SystemExit(f"expected one dataset h5 in {p}, found {[h.name for h in h5s]}")
        h5_path, dataset_dir = h5s[0], p
    else:
        h5_path, dataset_dir = p, p.parent
    cfg_path = _find_config(dataset_dir, args.config)
    cfg = yaml.safe_load(open(cfg_path))
    seed = int(cfg.get("seed", 0))
    mixture = args.mixture_config or cfg["mixture_config"]
    if not Path(mixture).is_absolute():
        mixture = str(_REPO / mixture)
    rr_root = args.rerendered_root or cfg["rerendered_root"]
    out_path = Path(args.out) if args.out else h5_path.with_name(h5_path.stem + ".sim_qpos.h5")
    print(f"[sim_qpos] {h5_path}\n[sim_qpos]   config {cfg_path.name} | seed {seed} | {mixture}", flush=True)

    # Cached across datasets: the index walk over the rerendered tree takes minutes on NFS.
    if mixture not in _TRAIN_CACHE:
        _TRAIN_CACHE[mixture] = se.select_episodes(mixture, "train")[0]  # same pool+order as the collector
    if rr_root not in _INDEX_CACHE:
        _INDEX_CACHE[rr_root] = _EpisodeIndex(rr_root)
    train_eps, index = _TRAIN_CACHE[mixture], _INDEX_CACHE[rr_root]

    src = h5py.File(h5_path, "r", locking=False)
    ep_len = src["ep_len"][:].astype(np.int64)
    ep_off = src["ep_offset"][:].astype(np.int64)
    ids = [x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in src["episode_ids"][:]]
    st = src["state"]
    actions_all = np.concatenate([st["left_command_state"][:], st["right_command_state"][:]], axis=1)
    prop_all = np.concatenate([st["left_arm_proprio"][:], st["right_arm_proprio"][:]], axis=1)
    src.close()
    N = int(ep_len.sum())

    tasks, sources = [], []
    for e, eid in enumerate(ids):
        m = _ID_RE.fullmatch(eid)
        if m is None:
            raise SystemExit(f"episode_id {eid!r} is not 'collected_<i>' — not a collect_wm_data dataset?")
        rng = np.random.default_rng([seed, int(m.group(1))])
        reset = train_eps[int(rng.integers(len(train_eps)))]  # the collector's first draw
        sources.append(reset["episode_id"])
        s = slice(ep_off[e], ep_off[e] + ep_len[e])
        tasks.append((e, str(index.find(reset["episode_id"])), actions_all[s].astype(np.float32),
                      prop_all[s].astype(np.float32)))

    t0 = time.perf_counter()
    errs = np.full(len(ids), np.nan)
    out, joints, nq = None, None, None
    workers = max(1, min(args.workers, len(tasks)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (e, qpos, err, fj) in enumerate(pool.map(_replay, tasks, chunksize=1), start=1):
            if out is None:
                nq, joints = qpos.shape[1], fj
                out = h5py.File(out_path, "w", locking=False)
                out.create_dataset("sim_qpos", shape=(N, nq), dtype=np.float64, chunks=(256, nq))
            elif qpos.shape[1] != nq:
                raise SystemExit(f"episode {ids[e]} has nq={qpos.shape[1]} != {nq}: mixed scene layouts")
            out["sim_qpos"][ep_off[e]: ep_off[e] + ep_len[e]] = qpos
            errs[e] = err
            if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
                el = time.perf_counter() - t0
                print(f"[sim_qpos]   {done}/{len(tasks)} episodes | {el:.0f}s "
                      f"({ep_len[:done].sum() / max(el, 1e-9):.0f} frames/s)", flush=True)

    bad = errs > args.tol
    str_dt = h5py.string_dtype(encoding="utf-8")
    out.create_dataset("ep_len", data=ep_len)
    out.create_dataset("ep_offset", data=ep_off)
    out.create_dataset("episode_ids", data=np.array(ids, dtype=object), dtype=str_dt)
    out.create_dataset("source_episode_ids", data=np.array(sources, dtype=object), dtype=str_dt)
    out.create_dataset("replay_proprio_max_err", data=errs)
    out.attrs.update({
        "source_h5": str(h5_path), "config": str(cfg_path), "seed": seed, "mixture_config": mixture,
        "nq": nq, "free_joint_names": [n for n, _ in joints], "free_joint_qposadr": [a for _, a in joints],
        "tol": args.tol, "n_bad": int(bad.sum()), "mujoco_version": mujoco.__version__,
        "created_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "convention": "sim_qpos[t] = MuJoCo qpos at frame t, BEFORE action t (aligned to the dataset h5)",
    })
    out.close()

    print(f"[sim_qpos]   {len(ids)} episodes, {N} frames -> {out_path} | free joints "
          f"{[f'{n}@{a}' for n, a in joints]} | replay proprio err max {np.nanmax(errs):.2e}", flush=True)
    if bad.any():
        print(f"[sim_qpos]   WARNING: {int(bad.sum())}/{len(ids)} episodes diverged (err > {args.tol:g}) — "
              f"likely an older collector version or a mujoco version mismatch; first few: "
              f"{[ids[k] for k in np.flatnonzero(bad)[:5]]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reconstruct sim_qpos for collect_wm_data datasets.")
    ap.add_argument("datasets", nargs="+", help="dataset dir(s) (<dst_root>/<task_name>) or h5 path(s)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8, help="replay processes")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="max |replayed - recorded| arm proprio before an episode is flagged")
    ap.add_argument("--config", default=None, help="config copy (default: the single *.yaml in the dataset dir)")
    ap.add_argument("--mixture-config", default=None, help="override cfg.mixture_config")
    ap.add_argument("--rerendered-root", default=None, help="override cfg.rerendered_root")
    ap.add_argument("--out", default=None, help="output path (single dataset only)")
    args = ap.parse_args()
    if args.out and len(args.datasets) > 1:
        raise SystemExit("--out only applies to a single dataset")
    for d in args.datasets:
        reconstruct(d, args)


if __name__ == "__main__":
    main()
