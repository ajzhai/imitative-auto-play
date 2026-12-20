#!/usr/bin/env python3
"""Shared closed-loop sim-eval driver + rollout-video helpers (controller-agnostic).

``run_eval(cfg, make_controller)`` rolls a controller out over held-out episodes in MuJoCo and
saves per-episode artifacts (actions, qpos, goal-distance metrics, goal montage, an mp4 with a
metrics-vs-time panel) + a summary, optionally launching the Viser viewer. Both the BC policy
(``policy.load``) and the world-model planner (``planning.run_planning``) call this with their
own ``make_controller``; the only difference between the two evals is the controller.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import yaml
from PIL import Image

from world_model import ae_io
from sim import sim_eval as se
from sim.metrics_util import METRIC_BASES, metric_pct_reductions
from sim.parallel import add_parallel_args, launch_shards  # re-exported for eval entrypoints


# ── rollout video (camera montage + metrics-vs-time panel) ─────────────────────
def save_montage(frames, out_dir: Path, fps: int = 2, max_width: int = 1280,
                 name: str = "rollout.mp4") -> Path:
    """Write montage frames (list of (H,W,3) uint8) as ``out_dir/name`` (mp4 via imageio+ffmpeg);
    fall back to a ``.gif`` of the same stem if no video backend is available. Returns the path."""
    imgs = [Image.fromarray(f) for f in frames]
    if imgs and imgs[0].width > max_width:
        s = max_width / imgs[0].width
        imgs = [im.resize((max_width, int(im.height * s))) for im in imgs]
    if not imgs:
        return out_dir / name
    try:
        import imageio.v2 as iio
        path = out_dir / name
        iio.mimwrite(path, [np.asarray(im) for im in imgs], fps=max(fps, 1),
                     codec="libx264", quality=8, macro_block_size=2)
        return path
    except Exception as exc:  # imageio-ffmpeg missing/unusable -> GIF
        path = out_dir / (Path(name).stem + ".gif")
        print(f"[eval] mp4 writer unavailable ({exc}); wrote GIF instead", flush=True)
        imgs[0].save(path, save_all=True, append_images=imgs[1:],
                     duration=int(1000 / max(fps, 1)), loop=0)
        return path


def _metric_panel_base(metrics: dict, width: int, panel_height: int, dpi: int = 100):
    """Render a static row of subplots (one per per-step metric) at exactly ``width`` px.

    Returns ``(base_rgb (H,width,3), panels, T)`` where each ``panels[i] = (cols, rows_val,
    r0, r1)``: the per-timestep x-pixel column, the value's y-pixel row, and the subplot's
    top/bottom rows. Lets us composite a moving indicator per frame without re-rendering
    matplotlib (which would be slow for hundreds of frames)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in ("proprio_dist", "rgb_err", "obj_pos_err", "obj_ang_err", "latent_dist", "reward")
            if isinstance(metrics.get(k), list) and len(metrics[k]) > 0]
    if not keys:
        raise ValueError("no per-step metrics to plot")
    T = len(metrics[keys[0]])
    x = np.arange(T)
    fig, axes = plt.subplots(1, len(keys), figsize=(width / dpi, panel_height / dpi),
                             dpi=dpi, squeeze=False)
    for ax, k in zip(axes[0], keys):
        ax.plot(x, np.asarray(metrics[k], dtype=float), lw=1.5)
        ax.set_title(k, fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_xlim(0, max(T - 1, 1))
        ax.margins(y=0.12)
    fig.tight_layout(pad=0.6)
    fig.canvas.draw()
    base = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    H, Wb = base.shape[:2]
    panels = []
    for ax, k in zip(axes[0], keys):
        y = np.asarray(metrics[k], dtype=float)
        cols = ax.transData.transform(np.column_stack([x, np.zeros(T)]))[:, 0]
        ys = ax.transData.transform(np.column_stack([x, y]))[:, 1]  # display y (origin bottom)
        bb = ax.get_window_extent()
        r0 = int(np.clip(round(H - bb.y1), 0, H - 1))
        r1 = int(np.clip(round(H - bb.y0), 0, H))
        panels.append((np.clip(np.round(cols).astype(int), 0, Wb - 1),
                       np.clip(np.round(H - ys).astype(int), 0, H - 1), r0, r1))
    plt.close(fig)
    if Wb != width:  # rescale columns if matplotlib rounded the pixel width
        sx = width / Wb
        base = np.asarray(Image.fromarray(base).resize((width, H)))
        panels = [(np.clip((c * sx).round().astype(int), 0, width - 1), rv, r0, r1)
                  for c, rv, r0, r1 in panels]
    return base, panels, T


def _panel_frame(base: np.ndarray, panels, t: int) -> np.ndarray:
    """Composite the moving current-timestep indicator (vertical line + marker) per subplot."""
    img = base.copy()
    for cols, rows_val, r0, r1 in panels:
        ti = min(t, len(cols) - 1)
        c = int(cols[ti])
        img[r0:r1, max(c - 1, 0):c + 2] = (220, 30, 30)                  # moving vertical line
        rv = int(np.clip(rows_val[ti], r0, r1 - 1))
        img[max(rv - 3, 0):rv + 4, max(c - 3, 0):c + 4] = (220, 30, 30)  # marker on the curve
    return img


def save_rollout_video(camera_frames, metrics: dict, out_dir: Path, fps: int = 30,
                       panel_height: int = 300, name: str = "rollout.mp4") -> Path:
    """``out_dir/name`` = per-step camera montage with a metrics-vs-time panel underneath, each
    plot carrying a moving current-timestep indicator (one subplot per per-step metric present,
    so a 3-key ``metrics`` dict yields 3 plots). Streams frames to the encoder (bounded memory).
    Falls back to a camera-only video if plotting/ffmpeg is unavailable."""
    if not camera_frames:
        return out_dir / name
    W = int(camera_frames[0].shape[1])
    try:
        import imageio.v2 as iio
        base, panels, _ = _metric_panel_base(metrics, W, panel_height)
    except Exception as exc:
        print(f"[eval] metric-plot video unavailable ({exc}); camera-only video", flush=True)
        return save_montage(camera_frames, out_dir, fps, name=name)
    path = out_dir / name
    try:
        with iio.get_writer(path, fps=max(fps, 1), codec="libx264", quality=8,
                            macro_block_size=2) as w:
            for t, cam in enumerate(camera_frames):
                w.append_data(np.concatenate([cam, _panel_frame(base, panels, t)], axis=0))
        return path
    except Exception as exc:
        print(f"[eval] mp4 writer failed ({exc}); camera-only fallback", flush=True)
        return save_montage(camera_frames, out_dir, fps, name=name)


# ── episode-loop driver ────────────────────────────────────────────────────────
def draw_plans(cfg: dict, episodes: list, chosen, rng, nh: int, env, *,
               tag: str = "[eval]", sharded: bool = False, shard: int = None) -> list:
    """Draw the ``(s0, goal)`` for every chosen slot -> ``[(slot, ep, qpos, s0, goal_spec), ...]``.

    Split out of :func:`run_eval` so other tools can reproduce EXACTLY the start/goal pairs an eval
    would roll out -- a BC-ceiling analysis (not part of this release) does, which is what makes its numbers comparable to
    a run of the same config. Behavior is unchanged: the draw order, the RNG consumption and the
    printed messages are the same as when this lived inline.

    ``chosen`` is the ordered episode-index array; the draw happens for every slot regardless of
    sharding, so each shard sees the identical pairs. ``env`` must be loaded with a model sharing
    the mixture's qpos layout (the filters project proprio and read free-body addresses from it).
    """
    E, n = len(episodes), len(chosen)
    min_k, max_k = int(cfg["min_k"]), int(cfg["max_k"])
    mg = cfg.get("multigoal")
    n_goals = gk = 0
    mg_mode = "sequence"
    if mg:
        n_goals, gk = int(mg["n_goals"]), int(mg["k"])
        mg_mode = str(mg.get("mode", "sequence"))
    # Optional start/goal movement filter. Uniformly drawn starts often land in a still stretch of
    # an episode, giving a goal the arm is already at -- those rollouts measure nothing. Require
    # ||proprio[g] - proprio[s0]||_2 >= min_proprio_delta (the same quantity the eval reports as
    # proprio_dist[0], and the same filter sim.make_eval_set applies). 0 / absent = off, and the
    # RNG stream is then byte-identical to before.
    # ``min_object_delta`` is the same idea for the SCENE OBJECTS: require the counted free bodies
    # to have actually moved between start and goal, summed position change in metres (the same
    # bodies and the same reduction the obj_pos_err metric uses, so the threshold reads in the
    # metric's own units). An arm that moves while every object stays put is a reach, not a
    # manipulation -- this is what separates them. Both filters are ANDed; either at 0 = off.
    min_move = float(cfg.get("min_proprio_delta", 0.0) or 0.0)
    min_obj = float(cfg.get("min_object_delta", 0.0) or 0.0)
    filtering = min_move > 0 or min_obj > 0
    n_redraws = n_dropped = 0

    plans = []  # (slot, ep, qpos, s0, goal_spec); goal_spec is an int (single) or a list (multigoal)
    qpos_cache: Dict[str, np.ndarray] = {}   # an episode can recur; parse its mcap once
    used_starts: Dict[int, set] = {}         # episode index -> starts already taken, to avoid
    repeats = n > E                          # drawing the identical rollout twice
    for slot, ei in enumerate(chosen):
        ep = episodes[int(ei)]
        if ep["episode_id"] not in qpos_cache:
            qpos_cache[ep["episode_id"]] = se.load_episode_qpos(
                se.find_episode_dir(cfg["rerendered_root"], ep["episode_id"]))
        qpos = qpos_cache[ep["episode_id"]]
        N = qpos.shape[0]
        # Need s0 in [nh-1, N-margin). Sequence multigoal needs the last goal s0+n_goals*k to exist;
        # random multigoal only needs a valid start (goals drawn from the whole episode); single-goal
        # needs the goal s0+min_k..max_k to exist.
        margin = (n_goals * gk if mg_mode == "sequence" else 1) if mg else min_k
        if N - margin <= nh - 1:
            if not sharded or shard == 0:
                print(f"{tag} skip slot {slot} {ep['episode_id']} (too short: {N})", flush=True)
            continue
        if filtering:
            if qpos.shape[1] != env.model.nq:
                raise ValueError(
                    f"{ep['episode_id']} has nq={qpos.shape[1]} but the env is loaded with "
                    f"nq={env.model.nq}; the proprio projection and free-body qpos addresses would "
                    f"both be wrong. The movement filters need every episode in the mixture to "
                    f"share a qpos layout (i.e. one task per eval).")
            prop = se.proprio_timeline(env, qpos).astype(np.float64) if min_move > 0 else None
            free_bodies = se.free_body_qposadrs(env.model) if min_obj > 0 else None

        def _object_moved(s0: int, g: int) -> float:
            """Summed position change of the counted objects between two frames, in metres.

            Bodies are selected against the GOAL pose, exactly as the metric does, so a parked
            off-scene object cannot satisfy the filter by drifting.
            """
            sel = se.select_object_bodies(free_bodies, np.stack([qpos[s0], qpos[g]]),
                                          cfg.get("object_bodies"), cfg.get("object_z_max"))
            return float(sum(np.linalg.norm(qpos[g][a:a + 3] - qpos[s0][a:a + 3]) for _, a in sel))

        # Draw (s0, goal); with a filter set, redraw until it passes. `tries == 1` when both are
        # off, so the RNG stream is then byte-identical to an unfiltered run.
        tries = (int(cfg.get("filter_tries", cfg.get("proprio_filter_tries", 200)))
                 if (filtering or repeats) else 1)
        s0 = goal_spec = None
        for _ in range(tries):
            s0 = int(rng.integers(nh - 1, N - margin))
            if mg and mg_mode == "random":
                goal_spec = [int(x) for x in rng.choice(N, size=n_goals, replace=N < n_goals)]
            elif mg:
                goal_spec = [min(s0 + i * gk, N - 1) for i in range(1, n_goals + 1)]
            else:
                goal_spec = min(s0 + int(rng.integers(min_k, max_k + 1)), N - 1)
            if repeats and s0 in used_starts.get(int(ei), ()):
                n_redraws += 1
                continue  # this exact start was already rolled out for this episode
            if not filtering:
                break
            goals = goal_spec if isinstance(goal_spec, list) else [goal_spec]
            ok = True
            if min_move > 0:
                ok = min(float(np.linalg.norm(prop[g] - prop[s0])) for g in goals) >= min_move
            if ok and min_obj > 0:
                ok = min(_object_moved(s0, g) for g in goals) >= min_obj
            if ok:
                break
            n_redraws += 1
        else:
            n_dropped += 1
            if not sharded or shard == 0:
                want = " and ".join(
                    [f"proprio >= {min_move}"] * (min_move > 0) +
                    [f"object >= {min_obj} m"] * (min_obj > 0))
                print(f"{tag} skip slot {slot} {ep['episode_id']}: no start/goal pair with "
                      f"{want} in {tries} draws", flush=True)
            continue
        used_starts.setdefault(int(ei), set()).add(s0)
        plans.append((slot, ep, qpos, s0, goal_spec))

    if filtering and (not sharded or shard == 0):
        want = ", ".join([f"proprio >= {min_move}"] * (min_move > 0) +
                         [f"object >= {min_obj} m"] * (min_obj > 0))
        print(f"{tag} movement filter ({want}): kept {len(plans)}/{len(chosen)} slots "
              f"({n_redraws} redraws, {n_dropped} dropped)", flush=True)
    return plans

def run_eval(cfg: dict, make_controller, no_viser: bool = False,
             shard: int = None, num_shards: int = 1, device=None,
             need_aes: bool = True, policy_cameras=None) -> None:
    """Roll ``make_controller(...)`` out over held-out episodes and save artifacts.

    ``make_controller(cfg, aes, device, mujoco_cams, env) -> controller`` builds the controller
    once (the env is available so it can read conventions like gripper indices). The controller
    must expose ``.n_history``, ``.reset(goal)``, ``.act(history)`` (see ``sim_eval.rollout``).

    ``shard``/``num_shards`` (set by the multi-GPU launcher, see ``maybe_launch_shards``): this
    process rolls out only the slots with ``slot % num_shards == shard`` and writes its results to
    ``summary_shard{shard}.json``. The (episode, s0, g) selection is drawn in a full ordered pass
    *before* sharding, so every shard — and a plain single-GPU run — see identical start/goal pairs.
    ``device`` overrides ``cfg["device"]`` (each shard gets its own ``cuda:<g>``).

    ``need_aes=False`` skips loading the DC-AEs entirely — an image-observation policy encodes the
    renders with its own backbone, so it needs no autoencoder (and no autoencoder checkpoints on disk).
    ``policy_cameras`` (the camera order the policy was TRAINED with) is checked against the data's
    order: the model's view embedding is per-view, so a permutation is a silent distribution shift
    with no shape error to catch it.
    """
    sharded = num_shards > 1 and shard is not None
    device = torch.device(device or cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    out_root = Path(cfg["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    tag = f"[shard {shard}/{num_shards} {device}]" if sharded else "[eval]"

    split = str(cfg.get("eval_split", "val"))  # "val" (held-out) | "train" | "all"
    episodes, ae_spec, cameras = se.select_episodes(cfg["mixture_config"], split)
    mujoco_cams = [cfg["camera_map"][c] for c in cameras]
    if policy_cameras is not None and list(policy_cameras) != list(cameras):
        raise ValueError(
            f"camera order mismatch: the policy was trained on {list(policy_cameras)} but this "
            f"data serves {list(cameras)}. The view embedding is per-view, so evaluating across a "
            f"permutation silently feeds every camera through the wrong embedding."
        )
    if need_aes:
        # The AEs are used ONLY to encode live renders (goal + per-step observations), never to read
        # stored latents -- so a dataset with no encoder provenance (an image-only preprocess dir,
        # ae_spec=None) is still usable as long as the config names the autoencoders the world model
        # was trained with. `ae_checkpoints: {camera: path}` does that.
        spec = cfg.get("ae_checkpoints") or ae_spec
        if spec is None:
            raise ValueError(
                f"{cfg['mixture_config']} carries no autoencoder provenance (an image-only "
                f"preprocess dir), so the DC-AEs this pipeline needs cannot be inferred. Add "
                f"`ae_checkpoints: {{camera: checkpoint}}` to the eval config naming the AEs the "
                f"world model was trained with, or pass need_aes=False if nothing needs them.")
        missing = [c for c in cameras if c not in spec]
        if missing:
            raise ValueError(f"ae_checkpoints is missing an entry for {missing}")
        uniq = {ck: ae_io.load_ae(ck, device) for ck in set(spec[c] for c in cameras)}
        aes = [uniq[spec[c]] for c in cameras]
    else:
        aes = None
        print(f"{tag} image-observation policy: skipping the DC-AE load", flush=True)
    print(f"{tag} {len(episodes)} {split!r}-split episodes | cameras {cameras} -> {mujoco_cams}", flush=True)

    # ``num_episodes`` is a number of ROLLOUTS, not of dataset episodes. Asking for more than the
    # split holds cycles through it: each pass is a fresh permutation, so every episode is used
    # floor(n/E) or ceil(n/E) times (never 3 draws from one episode and 0 from another, which
    # sampling with replacement would give). Repeated episodes get independent (s0, goal) draws,
    # and a repeat that lands on an already-used s0 is redrawn (see `used_starts` below).
    # n <= E keeps the original single-pass draw, so existing evals reproduce exactly.
    n, E = int(cfg.get("num_episodes", 4)), len(episodes)
    if n <= E:
        chosen = rng.choice(E, size=n, replace=False)
    else:
        passes = []
        while len(passes) * E < n:
            passes.append(rng.permutation(E))
        chosen = np.concatenate(passes)[:n]
        print(f"{tag} {n} rollouts over {E} {split!r} episodes "
              f"({n // E}-{-(-n // E)} start/goal pairs each)", flush=True)
    if cfg.get("max_rollouts") is not None:  # cap rollouts WITHOUT changing the RNG selection
        chosen = chosen[: int(cfg["max_rollouts"])]
    min_k, max_k = int(cfg["min_k"]), int(cfg["max_k"])

    # Multi-goal mode: instead of one goal per start, chase n_goals goals in turn, switching after
    # max_control_steps (sim runs continuously; metrics are averaged across the goals). Two layouts:
    #   "sequence" (default): goals at frames s0+k, s0+2k, ..., s0+n_goals*k (regular spacing).
    #   "random": n_goals frames sampled uniformly (no replacement) from the WHOLE episode [0, N-1],
    #             in fully random order (arbitrary reach targets, not a forward sweep).
    # Omit `multigoal` for the standard single-goal eval.
    mg = cfg.get("multigoal")
    if mg:
        n_goals, gk = int(mg["n_goals"]), int(mg["k"])
        mg_mode = str(mg.get("mode", "sequence"))

    # Build the env once (from the first chosen episode's scene) so make_controller can read env
    # conventions; the loop reloads the per-episode scene into it.
    first_dir = se.find_episode_dir(cfg["rerendered_root"], episodes[int(chosen[0])]["episode_id"])
    env = se.build_env(se.compile_scene(first_dir / "scene_assembled.xml"),
                       int(cfg["render_height"]), int(cfg["render_width"]))
    controller = make_controller(cfg, aes, device, mujoco_cams, env)
    nh = int(controller.n_history)

    # Plan pass: draw (s0, g) for every chosen slot IN ORDER, so the selection is identical whether
    # or not we shard (sharding only splits which slots this process actually rolls out). qpos is
    # kept so the rollout loop doesn't re-parse the mcap.
    plans = draw_plans(cfg, episodes, chosen, rng, nh, env,
                       tag=tag, sharded=sharded, shard=shard)

    summaries = []
    for slot, ep, qpos, s0, goal_spec in plans:
        if sharded and slot % num_shards != shard:
            continue
        env.reload_from_model(se.compile_scene(
            se.find_episode_dir(cfg["rerendered_root"], ep["episode_id"]) / "scene_assembled.xml"))

        # Create the episode output dir first so a controller can stream extra artifacts
        # (e.g. the CEM planner's per-iteration imagined videos) into it during the rollout.
        ep_out = out_root / f"ep_{slot:02d}_{ep['episode_id'][:18]}"
        ep_out.mkdir(parents=True, exist_ok=True)
        if hasattr(controller, "set_episode_output"):
            controller.set_episode_output(ep_out)

        if mg:
            desc = f"{n_goals} random goals {goal_spec}" if mg_mode == "random" \
                else f"{n_goals} goals @+{gk} -> frames {goal_spec[0]}..{goal_spec[-1]}"
            print(f"{tag} [{slot+1}/{len(chosen)}] {ep['episode_id']}  s0={s0} {desc}", flush=True)
            res = se.rollout_multigoal(
                env, controller, qpos, s0, goal_spec,
                mujoco_cams=mujoco_cams, aes=aes, device=device,
                n_exec=int(cfg["n_exec"]), max_steps_per_goal=int(cfg["max_control_steps"]),
                jpeg_quality=int(cfg.get("jpeg_quality", 95)),
                compute_latent_metric=bool(cfg.get("latent_metric", False)),
                object_bodies=cfg.get("object_bodies"), object_z_max=cfg.get("object_z_max"),
            )
        else:
            print(f"{tag} [{slot+1}/{len(chosen)}] {ep['episode_id']}  s0={s0} g={goal_spec} "
                  f"(Δ{goal_spec-s0})", flush=True)
            res = se.rollout(
                env, controller, qpos, s0, goal_spec,
                mujoco_cams=mujoco_cams, aes=aes, device=device,
                n_exec=int(cfg["n_exec"]), max_steps=int(cfg["max_control_steps"]),
                jpeg_quality=int(cfg.get("jpeg_quality", 95)),
                compute_latent_metric=bool(cfg.get("latent_metric", False)),
                object_bodies=cfg.get("object_bodies"), object_z_max=cfg.get("object_z_max"),
            )
        if slot == plans[0][0] and (not sharded or shard == 0):
            print(f"{tag} object metric counts {len(res['metrics']['obj_names'])} free "
                  f"bod{'y' if len(res['metrics']['obj_names']) == 1 else 'ies'}: "
                  f"{res['metrics']['obj_names']}"
                  + (f" (of {len(se.free_body_qposadrs(env.model))} in the scene)"
                     if len(res["metrics"]["obj_names"]) != len(se.free_body_qposadrs(env.model))
                     else ""), flush=True)
        np.save(ep_out / "actions.npy", res["actions"])
        np.save(ep_out / "qpos.npy", res["qpos"])
        np.save(ep_out / "start_qpos.npy", res["start_qpos"])
        with open(ep_out / "metrics.json", "w") as f:
            json.dump(res["metrics"], f, indent=2)
        Image.fromarray(np.concatenate(res["goal_images"], axis=1)).save(ep_out / "goal.png")
        save_rollout_video(res["montage_frames"], res["metrics"], ep_out, fps=int(cfg.get("mp4_fps", 30)))

        if mg:  # summary already goal-averaged {start,final,min} per metric base (see rollout_multigoal)
            S = res["summary"]
            print(f"        avg over {S['n_goals']} goals: "
                  f"proprio {S['proprio_start']:.3f}->{S['proprio_final']:.3f} | "
                  f"rgb {S['rgb_start']:.3f}->{S['rgb_final']:.3f}"
                  + (f" | obj pos {S['obj_pos_start']:.3f}->{S['obj_pos_final']:.3f} m" if "obj_pos_start" in S else "")
                  + (f" | latent {S['latent_start']:.1f}->{S['latent_final']:.1f}" if "latent_start" in S else "")
                  + f" | wrote {ep_out}", flush=True)
            summ = {"slot": slot, "episode": ep["episode_id"], "dir": str(ep_out),
                    "s0": int(s0), "goal_dt": gk, "result": res, **{k: v for k, v in S.items() if k != "n_goals"}}
            summaries.append(summ)
            continue

        m = res["metrics"]
        pd, rg, mp = m["proprio_dist"], m["rgb_err"], m["obj_pos_err"] or [float("nan")]
        ma = m["obj_ang_err"] or [float("nan")]
        ld = m.get("latent_dist") or []
        lat_str = f" | latent {ld[0]:.1f}->{ld[-1]:.1f} (min {min(ld):.1f})" if ld else ""
        print(f"        proprio {pd[0]:.3f}->{pd[-1]:.3f} (min {min(pd):.3f}) | "
              f"rgb {rg[0]:.3f}->{rg[-1]:.3f} (min {min(rg):.3f}) | "
              f"obj pos {mp[0]:.3f}->{mp[-1]:.3f} m{lat_str} | wrote {ep_out}", flush=True)
        summ = {"slot": slot, "episode": ep["episode_id"], "dir": str(ep_out),
                "s0": int(s0), "g": int(goal_spec),
                "proprio_start": pd[0], "proprio_final": pd[-1], "proprio_min": min(pd),
                "rgb_start": rg[0], "rgb_final": rg[-1], "rgb_min": min(rg),
                "obj_pos_start": mp[0], "obj_pos_final": mp[-1],
                "obj_ang_start": ma[0], "obj_ang_final": ma[-1],
                # Back-compat aliases: the object metric used to be mug-only and single-object.
                "mug_pos_start": mp[0], "mug_pos_final": mp[-1],
                "mug_ang_start": ma[0], "mug_ang_final": ma[-1],
                "goal_dt": m["goal_dt"], "result": res}
        if ld:
            summ["latent_start"], summ["latent_final"], summ["latent_min"] = ld[0], ld[-1], min(ld)
        summaries.append(summ)

    json_safe = [{k: v for k, v in s.items() if k != "result"} for s in summaries]
    summary_name = f"summary_shard{shard}.json" if sharded else "summary.json"
    with open(out_root / summary_name, "w") as f:
        json.dump(json_safe, f, indent=2)

    # Per-metric % reduction across episodes: (start - final) / start (>0 = improved). Excludes
    # tiny-initial-error episodes (see metrics_util.MIN_START) that would blow up the ratio. In
    # sharded mode this is per-shard; the launcher prints the combined figure after aggregation.
    reds = metric_pct_reductions(summaries)
    if reds:
        line = " | ".join(f"{b} mean {m:+.1f}% med {md:+.1f}% (n={k})" for b, (m, md, k) in reds.items())
        print(f"{tag} % reduction start->final: " + line, flush=True)
    print(f"{tag} done: {len(summaries)} rollouts in {out_root}", flush=True)

    if cfg.get("launch_viser", False) and not no_viser and not sharded and summaries:
        raise NotImplementedError("the interactive Viser viewer is not included in this release; "
                                  "set launch_viser: false.")


# ── multi-GPU sharding (subprocess-per-GPU; generic launcher lives in sim.parallel) ─────────────
def maybe_launch_shards(cfg: dict, args) -> bool:
    """Eval wrapper over ``sim.parallel.launch_shards``: shard episodes across ``--gpus`` and merge
    the per-shard ``summary_shard*.json`` into ``summary.json``. Returns True if it launched."""
    return launch_shards(args, cfg["output_dir"], aggregate=lambda: _aggregate_shards(cfg),
                         cleanup_globs=("summary_shard*.json",))


def _aggregate_shards(cfg: dict) -> None:
    """Merge ``summary_shard*.json`` into ``summary.json`` and print the combined % reductions."""
    out_root = Path(cfg["output_dir"])
    files = sorted(out_root.glob("summary_shard*.json"))
    summaries = []
    for f in files:
        with open(f) as fh:
            summaries.extend(json.load(fh))
    summaries.sort(key=lambda s: s.get("slot", 0))
    with open(out_root / "summary.json", "w") as fh:
        json.dump(summaries, fh, indent=2)
    reds = metric_pct_reductions(summaries)
    if reds:
        line = " | ".join(f"{b} mean {m:+.1f}% med {md:+.1f}% (n={k})" for b, (m, md, k) in reds.items())
        print("[eval] % reduction start->final (all shards): " + line, flush=True)
    print(f"[eval] done: {len(summaries)} rollouts from {len(files)} shards in {out_root}", flush=True)


# ── repeated runs (metric spread across stochastic policy samples) ───────────────
def run_repeats(cfg: dict, make_controller, repeats: int, *, no_viser: bool = False, device=None,
                need_aes: bool = True, policy_cameras=None) -> None:
    """Run the eval ``repeats`` times to measure the metric spread across stochastic policy samples.

    The episode selection (``run_eval``'s numpy RNG, seeded from ``cfg["seed"]``) is identical every
    run, so each run sees the SAME episodes / start / goal. Only the **torch** RNG is varied per run,
    so a diffusion policy draws different action samples each time. Each run writes to
    ``output_dir/run_NN/``; afterwards the per-episode spread across runs is written to
    ``spread.json`` and summarized. Reproducible: run ``i`` always uses torch seed ``seed*1e5 + i``.
    """
    base_out = Path(cfg["output_dir"])
    seed = int(cfg.get("seed", 0))
    for i in range(repeats):
        torch.manual_seed(seed * 100_000 + i)  # vary the policy's diffusion sampling per run
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed * 100_000 + i)
        print(f"[repeats] === run {i + 1}/{repeats} (torch seed {seed * 100_000 + i}) ===", flush=True)
        run_eval(dict(cfg, output_dir=str(base_out / f"run_{i:02d}")),
                 make_controller, no_viser=True, device=device,  # viser suppressed across repeats
                 need_aes=need_aes, policy_cameras=policy_cameras)
    _aggregate_repeats(base_out, repeats)


# Per-episode outcome fields whose across-run spread we retain in spread.json for reference.
_SPREAD_METRICS = ["obj_pos_final", "obj_ang_final", "proprio_final", "rgb_final", "latent_final"]


def _aggregate_repeats(base_out: Path, repeats: int) -> None:
    """Read ``run_NN/summary.json`` and quantify how the DISTANCE REDUCTION varies across runs.

    Each run is one stochastic policy sample over the same episodes. For each run we compute the
    per-metric % reduction exactly as the eval does (``metric_pct_reductions`` -> the median over
    episodes, which is the robust one), giving one reduction number per (metric, run). Their mean /
    std across runs (``reduction[base] = {median_by_run, mean_by_run}``) are written to
    ``spread.json`` alongside a per-episode final-value spread for reference, and printed.
    """
    base_out = Path(base_out)
    runs = [json.load(open(f)) if (f := base_out / f"run_{i:02d}" / "summary.json").exists() else []
            for i in range(repeats)]

    # (1) Distance-reduction spread: per-run % reduction (same aggregation as summary.json), then its
    # spread across runs. `median_by_run`/`mean_by_run` are the per-run median/mean-over-episodes.
    reduction: dict = {}
    for run in runs:
        if not run:
            continue
        for base, (mean_red, med_red, _n) in metric_pct_reductions(run).items():
            d = reduction.setdefault(base, {"median_by_run": [], "mean_by_run": []})
            d["median_by_run"].append(med_red)
            d["mean_by_run"].append(mean_red)

    # (2) Per-episode final-value spread (kept for reference; matched by slot across runs).
    meta = {}
    for run in runs:
        for ep in run:
            meta.setdefault(ep["slot"], (ep.get("episode"), ep.get("goal_dt")))
    episodes = []
    for slot in sorted(meta):
        episode, goal_dt = meta[slot]
        row = {"slot": slot, "episode": episode, "goal_dt": goal_dt}
        for m in _SPREAD_METRICS:
            a = np.asarray([ep[m] for run in runs for ep in run
                            if ep.get("slot") == slot and isinstance(ep.get(m), (int, float))], float)
            a = a[np.isfinite(a)]
            if a.size:
                row[m] = {"mean": float(a.mean()), "std": float(a.std()),
                          "min": float(a.min()), "max": float(a.max())}
        episodes.append(row)

    out = {"runs": repeats, "reduction": reduction, "episodes": episodes}
    with open(base_out / "spread.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[repeats] distance-reduction spread across {repeats} runs -> {base_out}/spread.json", flush=True)
    for base in METRIC_BASES:
        if base in reduction:
            meds = np.asarray(reduction[base]["median_by_run"], float)
            print(f"  {base}: median reduction {meds.mean():+.1f}% ± {meds.std():.1f}% "
                  f"[{meds.min():+.1f}, {meds.max():+.1f}] across {meds.size} runs", flush=True)
