#!/usr/bin/env python3
"""Total object and proprio motion of the episodes a mixture config selects, from sim qpos.

Input is a mixture YAML -- the same one a training run uses -- and the episodes are picked by
``sim_eval.select_episodes`` (default split ``train``), i.e. by the same ``_train_episode_selection``
the dataset uses: ``val_episodes`` held out, ``train_fraction`` / ``train_episodes`` / ``train_hours``
budgets, ``train_fraction_mode`` and its seed. So the analyzed subset is exactly what a run with
that YAML trained on. ``--train-hours H`` replaces the YAML's budget with ``train_hours: H`` for
every file -- per file, as in the YAML, so a 2-file mixture at ``--train-hours 1`` covers ~2 h.

Each data dir's ``meta.json`` gives its episode ids and source h5; per-frame qpos comes from:
  - ``sim.collect_auto_play`` datasets (``collected_<i>`` ids): the ``<h5 stem>.sim_qpos.h5`` sidecar
    written by ``sim.reconstruct_sim_qpos``; the scene is the episode's source reset episode.
  - mcap-sourced datasets: the rerendered episode with the same id (``sim_state.mcap`` +
    ``scene_assembled.xml``) under ``--rerendered-root``.

Per episode:
  object motion   every free body of the scene (``sim_eval.free_body_qposadrs``) except parked
                  ones: a body counts only if its height stays <= ``--object-z-max`` (default 2.0 m)
                  in EVERY frame (``sim_eval.select_object_bodies`` with the whole episode as the
                  reference). That keeps mug (1 body) and bottle (2) whole and drops the sweep
                  scene's parked trash, which sits 3-113 m off-scene and drifts tens of metres.
                  ``--object-bodies`` is an explicit allowlist instead.
                  translational = sum_t |p_t - p_{t-1}| (m); rotational = sum_t angle(q_{t-1}^-1 q_t)
                  (rad); summed over the counted bodies and also kept per body.
  proprio motion  path length of the 14-D policy-space proprio (``sim_eval.proprio_timeline``,
                  exactly what ``env.get_state()`` reports): sum_t |x_t - x_{t-1}|, plus arms only
                  (12 joints, rad) and grippers only (2, normalized [0,1]), since the full vector
                  mixes units.

Reported per data dir and overall, with the subset's duration (``episode_durations``, the same
definition ``train_hours`` budgets with) and per-hour rates. Object totals sum over bodies, so they
compare within a scene, not across scenes with different object counts.

``--bin-seconds 60`` additionally splits every episode by time since its first frame (real per-frame
timestamps: sim_state.mcap log times, or the data dir's timestamps.npy for collector datasets) and
reports, per bin, the mean ± std over the episodes that last through the whole bin.

    python -m analysis.analyze_object_motion configs/data/<mixture>.yaml [--train-hours 1] [--bin-seconds 60]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # file locking is broken on some NFS mounts

import h5py
import numpy as np
import yaml
from mcap.reader import make_reader

from sim import sim_eval as se
from sim.collect_auto_play import _EpisodeIndex
from world_model.latent_sequence_dataset import TRAIN_BUDGET_KEYS, episode_durations

_COLLECTED = re.compile(r"collected_\d+")


def _trans_steps(pos: np.ndarray) -> np.ndarray:
    """Per-step translation of ``(T, 3)`` positions -> ``(T-1,)`` (m)."""
    return np.linalg.norm(np.diff(pos, axis=0), axis=1)


def _rot_steps(quat: np.ndarray) -> np.ndarray:
    """Per-step rotation angle of ``(T, 4)`` wxyz quaternions -> ``(T-1,)`` (rad), from the relative
    rotation ``conj(q_{t-1}) * q_t`` via atan2 (exact at small angles, where arccos of a near-1 dot
    product is not; sign-invariant through ``|w|``)."""
    q = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    a, b = q[:-1], q[1:]
    w = np.sum(a * b, axis=1)
    v = a[:, :1] * b[:, 1:] - b[:, :1] * a[:, 1:] - np.cross(a[:, 1:], b[:, 1:])
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=1), np.abs(w))


_METRICS = ("obj_trans", "obj_rot", "prop", "prop_arm", "prop_grip")


def _load_mcap_qpos_times(ep_dir: Path) -> tuple:
    """``(qpos (T, nq), t (T,) seconds)`` from a rerendered episode's ``sim_state.mcap``."""
    qs, ts = [], []
    with open(Path(ep_dir) / "sim_state.mcap", "rb") as f:
        for _schema, _channel, m in make_reader(f).iter_messages():
            qs.append(json.loads(m.data)["qpos"])
            ts.append(m.log_time)
    return np.asarray(qs, dtype=np.float64), np.asarray(ts, dtype=np.float64) / 1e9


_ENV = None  # one renderer-free env per worker process, rebound to each episode's scene


def _episode_motion(task: tuple) -> dict:
    global _ENV
    ep_id, scene_dir, src, z_max, names, bin_s = task
    if src[0] == "sidecar":  # times: the data dir's timestamps.npy, aligned 1:1 with the sidecar
        _, path, off, n, wm_dir, d_off = src
        with h5py.File(path, "r", locking=False) as f:
            qpos = f["sim_qpos"][off: off + n]
        t = np.load(Path(wm_dir) / "timestamps.npy", mmap_mode="r")[d_off: d_off + n].astype(np.float64) / 1e9
    else:
        qpos, t = _load_mcap_qpos_times(Path(scene_dir))
    model = se.compile_scene(Path(scene_dir) / "scene_assembled.xml")
    if qpos.shape[1] != model.nq:
        raise ValueError(f"{ep_id}: qpos has {qpos.shape[1]} dims but the scene has nq={model.nq}")
    if _ENV is None:
        _ENV = se.MuJoCoYAMEnv(config=se.get_i2rt_sim_config(), render_cameras=False)
    _ENV.reload_from_model(model)  # proprio projection uses this scene's joint index maps

    free = se.free_body_qposadrs(model)
    counted = se.select_object_bodies(free, qpos, names, z_max)  # z test over EVERY frame
    T1 = max(len(qpos) - 1, 0)
    per_body = {n: (_trans_steps(qpos[:, a:a + 3]), _rot_steps(qpos[:, a + 3:a + 7])) for n, a in counted}
    dP = np.diff(se.proprio_timeline(_ENV, qpos), axis=0)
    grip = list(_ENV._gripper_indices)
    arm = [i for i in range(dP.shape[1]) if i not in grip]
    steps = {  # (T-1,) per-step increment of each metric, step i = frame i -> i+1
        "obj_trans": sum((v[0] for v in per_body.values()), np.zeros(T1)),
        "obj_rot": sum((v[1] for v in per_body.values()), np.zeros(T1)),
        "prop": np.linalg.norm(dP, axis=1),
        "prop_arm": np.linalg.norm(dP[:, arm], axis=1),
        "prop_grip": np.linalg.norm(dP[:, grip], axis=1),
    }
    rec = {"episode_id": ep_id, "frames": int(len(qpos)), "n_free_bodies": len(free),
           "duration_s": float(t[-1] - t[0]) if len(t) > 1 else 0.0,
           "objects": {n: [float(v[0].sum()), float(v[1].sum())] for n, v in per_body.items()},
           **{k: float(v.sum()) for k, v in steps.items()}}
    if bin_s:
        # A step belongs to the bin holding the time its END frame is reached, measured from the
        # episode's first frame. A bin is "full" when the episode's frames cover through its end:
        # covered time = duration + one frame interval, judged with half an interval of slack, so a
        # 9000-frame "5-minute" episode fills minute 5 even with truncated-ns 30 Hz timestamps
        # (collect_wm_data stamps 33,333,333 ns, which leaves 9000 frames 3 us short of 300 s).
        rel = t[1:] - t[0]
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        nb = int(np.ceil(rec["duration_s"] / bin_s)) if rec["duration_s"] > 0 else 0
        b = np.minimum((rel // bin_s).astype(int), max(nb - 1, 0))
        rec["bins"] = {k: np.bincount(b, weights=v, minlength=nb)[:nb].tolist() for k, v in steps.items()}
        rec["bin_full"] = [bool(rec["duration_s"] + dt >= (k + 1) * bin_s - 0.5 * dt) for k in range(nb)]
    return rec


def _mixture_with_hours(path: str, hours: float) -> str:
    """Copy of the mixture YAML whose only training budget is ``train_hours: hours`` (per file)."""
    cfg = yaml.safe_load(open(path))
    for scope in [cfg] + list(cfg["files"]):
        for k in TRAIN_BUDGET_KEYS:
            scope.pop(k, None)
    cfg["train_hours"] = float(hours)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(cfg, tmp)
    tmp.close()
    return tmp.name


def _find_sidecar(source_h5: str, search_root) -> Path:
    src = Path(source_h5)
    cand = src.with_name(src.stem + ".sim_qpos.h5")
    if cand.exists():
        return cand
    if search_root:
        hits = sorted(Path(search_root).rglob(cand.name))
        if hits:
            return hits[0]
    raise SystemExit(f"no sim_qpos sidecar for collect_wm_data dataset {src} (looked for {cand}"
                     + (f" and under {search_root}" if search_root else "")
                     + "); run `python -m sim.reconstruct_sim_qpos` on it first, or pass --sim-qpos-root.")


def _plan(episodes: List[dict], index: _EpisodeIndex, args) -> tuple:
    """Group the selected episodes by data dir and resolve each one's qpos source + scene."""
    by_dir: Dict[str, List[dict]] = defaultdict(list)
    for e in episodes:
        by_dir[e["wm_latents_dir"]].append(e)
    names = [s for s in args.object_bodies.split(",") if s] if args.object_bodies else None
    z_max = None if str(args.object_z_max).lower() == "none" else float(args.object_z_max)
    tasks, files, skipped = [], [], []
    for wm_dir, eps in by_dir.items():
        meta = json.load(open(Path(wm_dir) / "meta.json"))
        k_of = {eid: k for k, eid in enumerate(meta["episode_ids"])}
        dur = episode_durations(wm_dir)
        collector = all(_COLLECTED.fullmatch(e["episode_id"]) for e in eps)
        kept = []
        if collector:
            sidecar = _find_sidecar(meta["source"], args.sim_qpos_root)
            with h5py.File(sidecar, "r", locking=False) as f:
                dec = lambda a: [x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in a]
                row = {eid: (int(o), int(n), s, float(err)) for eid, o, n, s, err in zip(
                    dec(f["episode_ids"][:]), f["ep_offset"][:], f["ep_len"][:],
                    dec(f["source_episode_ids"][:]), f["replay_proprio_max_err"][:])}
                tol = float(f.attrs.get("tol", 1e-4))
            for e in eps:
                off, n, src_ep, err = row[e["episode_id"]]
                if n != e["ep_len"]:
                    raise SystemExit(f"{sidecar}: {e['episode_id']} has {n} frames, data dir has {e['ep_len']}")
                if not err <= tol:  # a diverged replay means the qpos is wrong: leave it out
                    skipped.append(e["episode_id"])
                    continue
                kept.append(e)
                tasks.append((e["episode_id"], str(index.find(src_ep)),
                              ("sidecar", str(sidecar), off, n, wm_dir, int(e["ep_offset"])),
                              z_max, names, args.bin_seconds))
            kind = f"collect_wm_data (sidecar {sidecar.name})"
        else:
            for e in eps:
                kept.append(e)
                tasks.append((e["episode_id"], str(index.find(e["episode_id"])), ("mcap",), z_max, names,
                              args.bin_seconds))
            kind = "mcap-sourced (rerendered sim_state)"
        files.append({"data_dir": wm_dir, "kind": kind, "episode_ids": [e["episode_id"] for e in kept],
                      "hours": float(sum(dur[k_of[e["episode_id"]]] for e in kept)) / 3600.0})
    return tasks, files, skipped


def _summarize(recs: List[dict], hours: float) -> dict:
    s = {k: float(sum(r[k] for r in recs)) for k in ("obj_trans", "obj_rot", "prop", "prop_arm", "prop_grip")}
    bodies = defaultdict(lambda: [0.0, 0.0])
    for r in recs:
        for n, (t, a) in r["objects"].items():
            bodies[n][0] += t
            bodies[n][1] += a
    return {"episodes": len(recs), "frames": int(sum(r["frames"] for r in recs)), "hours": hours, **s,
            "per_hour": {k: v / hours for k, v in s.items()} if hours > 0 else {},
            "bodies": dict(bodies)}


def _summarize_bins(recs: List[dict], bin_s: float) -> List[dict]:
    """Per bin: mean/std of each metric over the episodes that cover the WHOLE bin (a partially
    covered bin would understate that episode's motion), plus how many episodes ended inside it."""
    nb = max((len(r.get("bins", {}).get("prop", [])) for r in recs), default=0)
    out = []
    for k in range(nb):
        full = [r for r in recs if len(r["bin_full"]) > k and r["bin_full"][k]]
        row = {"bin": k, "t0_s": k * bin_s, "t1_s": (k + 1) * bin_s, "n": len(full),
               "n_partial": sum(1 for r in recs if len(r["bin_full"]) > k and not r["bin_full"][k])}
        for m in _METRICS:
            v = np.asarray([r["bins"][m][k] for r in full], dtype=np.float64)
            row[m] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0] if len(v) else [np.nan, np.nan]
        out.append(row)
    return out


def _print_bins(rows: List[dict], bin_s: float) -> None:
    if not rows:
        return
    unit, scale = ("min", 60.0) if bin_s % 60 == 0 else ("s", 1.0)
    print(f"  per-{bin_s:g}s bins (mean ± std over episodes covering the whole bin)")
    print(f"  {'bin':>11s} {'n':>4s} {'obj trans (m)':>15s} {'obj rot (rad)':>15s} "
          f"{'arms (rad)':>15s} {'grippers':>13s} {'proprio 14-D':>15s}")
    for r in rows:
        lab = f"{r['t0_s'] / scale:g}-{r['t1_s'] / scale:g} {unit}"
        cells = "".join(f" {r[m][0]:8.2f}±{r[m][1]:<6.2f}" for m in _METRICS[:2])
        cells += f" {r['prop_arm'][0]:8.1f}±{r['prop_arm'][1]:<6.1f} {r['prop_grip'][0]:6.1f}±{r['prop_grip'][1]:<6.1f}"
        cells += f" {r['prop'][0]:8.1f}±{r['prop'][1]:<6.1f}"
        part = f"   (+{r['n_partial']} ended inside)" if r["n_partial"] else ""
        print(f"  {lab:>11s} {r['n']:>4d}{cells}{part}")


def _print_block(title: str, s: dict) -> None:
    ph = s["per_hour"]
    print(f"\n{title}\n  {s['episodes']} episodes, {s['frames']} frames, {s['hours']:.2f} h")
    print(f"  {'':22s}{'total':>12s}{'per hour':>12s}")
    for k, label in [("obj_trans", "object trans (m)"), ("obj_rot", "object rot (rad)"),
                     ("prop", "proprio 14-D"), ("prop_arm", "  arms (rad)"), ("prop_grip", "  grippers")]:
        print(f"  {label:22s}{s[k]:12.1f}{ph.get(k, float('nan')):12.1f}")
    for n, (t, a) in sorted(s["bodies"].items()):
        print(f"  body {n:17s}{t:12.1f} m {a:10.1f} rad")
    if "bins" in s:
        _print_bins(s["bins"], s["bin_seconds"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Total object + proprio motion of a mixture's episodes.")
    ap.add_argument("mixture_config", help="mixture YAML, as used for training")
    ap.add_argument("--train-hours", type=float, default=None,
                    help="replace the YAML's training budget with train_hours (per file)")
    ap.add_argument("--split", choices=["train", "val", "all"], default="train")
    ap.add_argument("--object-z-max", default="2.0",
                    help="count a free body only if its z stays <= this in every frame; 'none' = all")
    ap.add_argument("--object-bodies", default=None, help="comma-separated body allowlist (overrides z test)")
    ap.add_argument("--rerendered-root", default="data/rerendered")
    ap.add_argument("--sim-qpos-root", default=None,
                    help="where to search for .sim_qpos.h5 sidecars if not next to meta.json's source h5")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bin-seconds", type=float, default=None,
                    help="also report motion per time bin within an episode, e.g. 60 = per minute")
    ap.add_argument("--out", default=None, help="write per-episode records + summaries as JSON")
    args = ap.parse_args()

    cfg_path = args.mixture_config
    if args.train_hours is not None:
        cfg_path = _mixture_with_hours(cfg_path, args.train_hours)
    try:
        episodes, _, _ = se.select_episodes(cfg_path, args.split)
    finally:
        if cfg_path != args.mixture_config:
            os.unlink(cfg_path)
    index = _EpisodeIndex(args.rerendered_root)
    tasks, files, skipped = _plan(episodes, index, args)
    if skipped:
        print(f"[motion] WARNING: skipped {len(skipped)} episode(s) whose sim_qpos replay diverged: "
              f"{skipped[:5]}", flush=True)

    t0 = time.perf_counter()
    recs: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(tasks)))) as pool:
        for i, r in enumerate(pool.map(_episode_motion, tasks, chunksize=1), start=1):
            recs[r["episode_id"]] = r
            if i % max(1, len(tasks) // 10) == 0 or i == len(tasks):
                print(f"[motion]   {i}/{len(tasks)} episodes | {time.perf_counter() - t0:.0f}s", flush=True)

    summaries = []
    for f in files:
        s = _summarize([recs[e] for e in f["episode_ids"]], f["hours"])
        s.update(data_dir=f["data_dir"], kind=f["kind"])
        if args.bin_seconds:
            s.update(bins=_summarize_bins([recs[e] for e in f["episode_ids"]], args.bin_seconds),
                     bin_seconds=args.bin_seconds)
        summaries.append(s)
        _print_block(f"== {Path(f['data_dir']).name}  [{f['kind']}]", s)
    overall = _summarize(list(recs.values()), sum(f["hours"] for f in files))
    if args.bin_seconds:
        overall.update(bins=_summarize_bins(list(recs.values()), args.bin_seconds), bin_seconds=args.bin_seconds)
    if len(files) > 1:
        _print_block("== overall (object totals sum different scenes if the mixture mixes tasks)", overall)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"mixture_config": args.mixture_config, "split": args.split,
                       "train_hours_override": args.train_hours, "object_z_max": args.object_z_max,
                       "files": summaries, "overall": overall, "skipped": skipped,
                       "episodes": list(recs.values())}, fh, indent=1)
        print(f"\n[motion] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
