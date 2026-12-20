"""Cross-entropy-method (CEM) visual MPC with the generative world model (GWM).

At each replan the planner optimizes a length-``horizon`` action trajectory by the GWM's
predicted **distance to the goal**, in DC-AE **latent** space (default, cheap) or **RGB**
space (decode candidate latents). The cost is either the **terminal** distance (default) or
the **sum** over all predicted steps (``cost_agg``). It implements the controller
interface used by ``sim.sim_eval.rollout`` (``n_history``, ``reset(goal)``, ``act(history)``),
so it drops into the same closed-loop sim-eval pipeline as the BC policy.

CEM runs in the GWM's *normalized* action space (using its ``act_mean``/``act_std`` buffers) so
the per-dim exploration scale is balanced; candidates are denormalized to raw ``command_state``
before the GWM (which re-normalizes) and before execution. Gripper dims are clipped to [0,1].
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch

from world_model import ae_io

# NOTE: ``sim.sim_eval`` (MuJoCo + xdof_sim) and ``sim.eval_common`` (video) are imported *lazily*
# inside the two methods that need them (``act`` -> ``se.encode_obs``; ``_render_imagined`` ->
# ``se._montage`` + ``save_rollout_video``). This keeps ``import planning.planner`` sim-free so the
# world-model-only tools can reuse the planner without
# pulling in MuJoCo/xdof-sim. The closed-loop sim eval still triggers those imports via ``act``.


def _colored_noise(n_samples: int, horizon: int, dim: int, smooth: float, device, dtype,
                   const_dims=None):
    """White noise smoothed along the horizon with an AR(1) recursion (unit marginal variance):
    ``e_t = smooth·e_{t-1} + sqrt(1-smooth²)·w_t``. ``smooth=0`` → white noise. Temporal
    correlation yields smooth action trajectories (cf. iCEM), which explore far better in the
    high-dim plan space than independent per-step jitter.

    ``const_dims`` (e.g. the gripper channels) are held CONSTANT over the horizon — one draw per
    candidate, broadcast across time. A near-binary gripper must close and *hold* to grasp;
    independent per-step noise makes it flicker open/closed, so no stable prehensile grasp forms.
    A single per-plan offset lets CEM still explore the gripper level without introducing jitter."""
    noise = torch.randn(n_samples, horizon, dim, device=device, dtype=dtype)
    if smooth > 0:
        a = float(smooth)
        b = (1.0 - a * a) ** 0.5
        for t in range(1, horizon):
            noise[:, t] = a * noise[:, t - 1] + b * noise[:, t]
    if const_dims:
        idx = torch.as_tensor(list(const_dims), device=device, dtype=torch.long)
        noise[:, :, idx] = noise[:, :1, idx].expand(n_samples, horizon, idx.numel())
    return noise


def cem_plan(objective, mu0: torch.Tensor, *, n_samples: int, n_iters: int, n_elites: int,
             init_sigma: float, sigma_floor: float, momentum: float, smooth: float = 0.0,
             on_iter=None, init_population=None, const_dims=None,
             elite_reduce: str = "mean", pop_reseed: str = "elite") -> torch.Tensor:
    """Gaussian CEM over a (horizon, A) action plan in normalized space, with optional
    temporally-correlated (colored) sampling noise.

    ``objective(z) -> cost (N,)`` scores a batch of normalized plans ``z (N, horizon, A)``
    (lower is better). ``on_iter(it, z, cost)`` (optional) is called each iteration after
    scoring — used to capture intermediate candidates for visualization.

    ``init_population`` (optional, ``(n_samples, horizon, A)`` normalized): if given, it is used
    verbatim as the **iteration-0** candidate set instead of Gaussian draws around ``mu0`` — e.g.
    independent samples from another policy. Elites are taken from it and the mean/std are refit as
    usual, so ``init_sigma`` plays no role on iter 0; later iterations sample normally around the
    refit mean.

    ``elite_reduce`` picks the returned/executed plan: ``"mean"`` = the refit elite mean (standard
    CEM); ``"best"`` = the single lowest-cost candidate seen across all iterations. Either way the
    elite *mean* still drives the sampling distribution each iteration — ``"best"`` only changes the
    return. Prefer ``"best"`` for few iterations / multimodal elites, where the mean is a
    non-committed average of distinct strategies (e.g. a half-open gripper that drops the object).

    ``pop_reseed`` controls how the ``init_population`` (iter-0) hands off to the Gaussian iterations
    that follow: ``"elite"`` refits the sampling distribution to the elite mean/std (standard);
    ``"best"`` re-centers it on the single top-1 candidate with a fresh ``init_sigma`` — i.e. pick
    the best proposal, then locally Gaussian-refine *that one* (needs ``n_iters > 1`` to refine).
    Returns the chosen normalized plan ``(horizon, A)``.
    """
    mu = mu0.clone()
    horizon, dim = mu.shape
    # init_sigma may be a scalar (uniform) or a per-dim vector (A,) — e.g. separate
    # left/right-arm exploration scales; broadcast it over the horizon.
    sig = torch.as_tensor(init_sigma, device=mu.device, dtype=mu.dtype)
    sigma0 = sig.expand(horizon, dim).clone() if sig.ndim else torch.full_like(mu, float(sig))
    sigma = sigma0.clone()
    best_z, best_c = None, float("inf")
    for it in range(n_iters):
        from_pop = it == 0 and init_population is not None
        if from_pop:
            z = init_population                              # externally-provided iter-0 candidates
        else:
            noise = _colored_noise(n_samples, horizon, dim, smooth, mu.device, mu.dtype, const_dims)
            z = mu + sigma * noise
        cost = objective(z)                                  # (N,)
        if on_iter is not None:
            on_iter(it, z, cost)
        b = int(cost.argmin())                               # best single candidate this iteration
        if float(cost[b]) < best_c:
            best_c, best_z = float(cost[b]), z[b].clone()
        if from_pop and pop_reseed == "best":
            # Seed the Gaussian search on the top-1 proposal (fresh init_sigma), not the elite set.
            mu, sigma = z[b].clone(), sigma0.clone()
        else:
            elite = z[torch.topk(cost, n_elites, largest=False).indices]  # (n_elites, horizon, A)
            mu = momentum * mu + (1 - momentum) * elite.mean(dim=0)
            sigma = momentum * sigma + (1 - momentum) * elite.std(dim=0)
            sigma = sigma.clamp_min(sigma_floor)
    return best_z if elite_reduce == "best" else mu


class CEMPlanner:
    """GWM + CEM controller. ``n_history = wm.num_hist`` context frames."""

    def __init__(self, wm, aes, device, mujoco_cams: List[str], gripper_indices: List[int], *,
                 horizon: int = 15, distance: str = "latent", cost_agg: str = "terminal",
                 reward_weight: float = 50.0, gate_threshold: float = 40.0,
                 gate_bonus: float = -100.0, elite_reduce: str = "mean",
                 pop_reseed: str = "elite",
                 n_samples: int = 256, n_iters: int = 3, n_elites: int = 32,
                 init_sigma: float = 0.5,
                 init_sigma_left: float = None, init_sigma_right: float = None,
                 sigma_floor: float = 0.1, momentum: float = 0.0, smooth: float = 0.0,
                 batch_size: int = 128, n_exec: int = 8, image_size: int = 224,
                 jpeg_quality: int = 95, save_intermediate: bool = False,
                 intermediate_fps: int = 30, reward_model=None,
                 gripper_coherent: bool = True) -> None:
        assert distance in ("latent", "rgb", "reward", "blend", "gated"), distance
        if distance in ("reward", "blend", "gated") and reward_model is None:
            raise ValueError(f"distance={distance!r} needs a reward model (set reward_checkpoint).")
        assert cost_agg in ("terminal", "sum"), cost_agg
        assert elite_reduce in ("mean", "best"), elite_reduce
        assert pop_reseed in ("elite", "best"), pop_reseed
        self.wm = wm
        self.aes = aes
        self.device = device
        self.mujoco_cams = mujoco_cams
        self.gripper_idx = list(gripper_indices)
        # Sample the gripper channels as a single per-plan offset (constant over the horizon)
        # instead of independent per-step Gaussian noise, so the grasp command doesn't jitter.
        self.noise_const_dims = self.gripper_idx if gripper_coherent else None
        # World-model frameskip: the WM steps `frameskip` real control-steps at a time, with each
        # WM-step action a chunk of `frameskip` raw actions and its context/pred frames spaced
        # `frameskip` apart (see dataset.LatentSequenceDataset). The planner still plans + executes
        # at RAW (per-step) resolution and only chunks when calling the WM (see _wm_rollout).
        self.frameskip = int(getattr(wm, "frameskip", 1))
        self.num_hist = int(wm.num_hist)                 # WM context frames (spaced `frameskip` apart)
        # Consecutive real frames the controller must bootstrap/keep so we can subsample num_hist of
        # them at stride frameskip (ending at the current frame).
        self.n_history = (self.num_hist - 1) * self.frameskip + 1
        self.horizon = horizon
        assert horizon % self.frameskip == 0, (
            f"planning.horizon={horizon} must be divisible by the WM frameskip={self.frameskip}")
        self.distance = distance
        self.cost_agg = cost_agg
        self.reward_weight = float(reward_weight)
        self.gate_threshold, self.gate_bonus = float(gate_threshold), float(gate_bonus)
        self.elite_reduce = elite_reduce
        self.pop_reseed = pop_reseed
        self.n_samples, self.n_iters, self.n_elites = n_samples, n_iters, n_elites
        self.init_sigma, self.sigma_floor, self.momentum = init_sigma, sigma_floor, momentum
        self.smooth = smooth
        self.batch_size = batch_size
        self.n_exec = n_exec
        self.image_size, self.jpeg_quality = image_size, jpeg_quality
        # Per-dim action normalization for scale-aware sampling, in RAW (single-step) action space.
        # The GWM's buffers are the raw per-dim stats tiled `frameskip` times (chunked-action layout,
        # see LatentSequenceDataset._load_norm_stats), so the first raw-action-dim slice recovers the
        # raw stats. The plan, BC proposals, gripper indices, and execution are all raw; only the
        # action fed to the WM is chunked (and the WM re-normalizes it with its own tiled buffers).
        wm_am, wm_as = wm.act_mean.reshape(-1).to(device), wm.act_std.reshape(-1).to(device)
        self.act_dim = wm_am.numel() // self.frameskip     # raw action dim (A)
        self.act_mean = wm_am[: self.act_dim]  # (A,)
        self.act_std = wm_as[: self.act_dim]   # (A,)
        # Per-dim initial exploration std, optionally distinct for the left arm (first half of
        # the action dims) and right arm (second half); falls back to the scalar init_sigma.
        self.init_sigma_vec = self.per_arm_vec(  # (A,)
            init_sigma, init_sigma_left, init_sigma_right)
        self.save_intermediate = save_intermediate
        self.intermediate_fps = intermediate_fps
        # Optional learned reward model (MultiViewRewardModel): plotted alongside the distance
        # metrics in the intermediate imagined-rollout videos. Diagnostic only — not a CEM cost.
        self.reward_model = reward_model
        self.intermediate_dir = None
        self._replan_idx = 0
        self._ctx_lat = self._ctx_prop = self._ctx_act = None
        self.goal_lat = None          # (1,V,C,h,w)
        self.goal_rgb = None          # (1,V,3,Hs,Ws), for distance="rgb"
        self.goal_proprio_vec = None  # (Dp,), for the imagined proprio-dist plot
        self.goal_rgb_dec = None      # [V x (Hs,Ws,3) uint8], for imagined videos
        self._mu_n = None             # warm-start (normalized mean), (horizon, A)
        # When capturing intermediate videos we retain the *scoring* rollout's predictions so the
        # visualized candidate is rendered from the exact trajectory that produced its cost (the WM
        # rollout is stochastic — a fresh re-roll would show a different distance than the ranking).
        self._retain_pred = False
        self._score_pred_lat = None   # (N, horizon, V, C, h, w) from the last scored batch
        self._score_pred_prop = None  # (N, horizon, Dp)

    def per_arm_vec(self, default, left=None, right=None) -> torch.Tensor:
        """Build a per-dim ``(A,)`` vector: ``default`` on every action dim, optionally overridden
        for the left arm (first half of the dims) and right arm (second half). Shared by the
        per-arm ``init_sigma`` and the hybrid controller's per-arm ``bc_noise``."""
        A = self.act_mean.numel()
        v = torch.full((A,), float(default), device=self.act_mean.device, dtype=self.act_mean.dtype)
        if left is not None:
            v[: A // 2] = float(left)
        if right is not None:
            v[A // 2 :] = float(right)
        return v

    def set_episode_output(self, ep_out) -> None:
        """Called by run_eval before each episode: where to stream intermediate videos."""
        self.intermediate_dir = Path(ep_out) / "intermediate"
        if self.save_intermediate:
            self.intermediate_dir.mkdir(parents=True, exist_ok=True)
        self._replan_idx = 0

    def _decode_uint8(self, lat) -> list:
        """Decode per-view latents (V,C,h,w) -> list of (Hs,Ws,3) uint8 RGB."""
        return [(ae_io.decode_latents(self.aes[v], lat[v]).clamp(0, 1) * 255).round()
                .byte().permute(1, 2, 0).cpu().numpy() for v in range(len(self.aes))]

    def reset(self, goal: dict) -> None:
        self.goal_lat = goal["lat"]
        self.goal_proprio_vec = goal["proprio"][0] if goal.get("proprio") is not None else None
        self._mu_n = None
        self._replan_idx = 0
        if self.distance == "rgb":
            self.goal_rgb = torch.stack(
                [ae_io.decode_latents(self.aes[v], self.goal_lat[:, v]) for v in range(self.goal_lat.shape[1])],
                dim=1,
            )  # (1,V,3,Hs,Ws)
        if self.save_intermediate:
            self.goal_rgb_dec = self._decode_uint8(self.goal_lat[0])  # decoded goal cams (uint8)

    def _denorm(self, z: torch.Tensor) -> torch.Tensor:
        a = z * self.act_std + self.act_mean
        if self.gripper_idx:
            a[..., self.gripper_idx] = a[..., self.gripper_idx].clamp(0.0, 1.0)
        return a

    def _wm_rollout(self, ctx_lat, ctx_prop, ctx_act, plan_raw):
        """Roll RAW plans through the WM, chunking actions by ``frameskip``. All inputs batched to b:
        ``ctx_lat (b,num_hist,V,C,h,w)``, ``ctx_prop (b,num_hist,Dp)``, ``ctx_act (b,num_hist,fs*A)``
        already chunked, ``plan_raw (b,horizon,A)`` raw. The plan is reshaped into ``horizon//fs``
        WM-steps of ``fs*A`` (matching the training chunking); the WM re-normalizes internally.
        Returns ``(pred_lat, pred_prop)`` with ``horizon//fs`` WM-steps (spaced fs real steps)."""
        b, hz = plan_raw.shape[:2]
        fs = self.frameskip
        future = plan_raw.reshape(b, hz // fs, fs * self.act_dim)     # (b, horizon//fs, fs*A)
        action = torch.cat([ctx_act, future], dim=1)                 # (b, num_hist + horizon//fs, fs*A)
        return self.wm.rollout(ctx_lat, ctx_prop, action, hz // fs)

    @torch.no_grad()
    def _plan_cost(self, ctx_lat, ctx_prop, ctx_actions, z: torch.Tensor) -> torch.Tensor:
        """z (N,horizon,A) normalized plans -> distance-to-goal cost (N,).

        ``cost_agg="terminal"`` scores only the final predicted step; ``"sum"`` sums the
        per-step cost over all ``horizon`` predicted steps (rewards reaching the goal sooner and
        staying near it). The per-step cost (lower = better) is set by ``distance`` — see
        ``_step_cost``: DC-AE latent L2, decoded-RGB error, the learned reward, or a latent+reward
        blend. RGB + ``"sum"`` decodes every step of every candidate and is correspondingly heavy.
        """
        a_raw = self._denorm(z)  # (N,horizon,A) raw command_state
        N = a_raw.shape[0]
        costs = []
        lat_keep, prop_keep = [], []  # scored trajectories, kept only when _retain_pred (for viz)
        for i in range(0, N, self.batch_size):
            ar = a_raw[i : i + self.batch_size]  # (b, horizon, A) raw plan
            b = ar.shape[0]
            pred_lat, pred_prop = self._wm_rollout(
                ctx_lat.expand(b, -1, -1, -1, -1, -1), ctx_prop.expand(b, -1, -1),
                ctx_actions.expand(b, -1, -1), ar)
            # Steps contributing to the cost: all of them for "sum", else just the terminal.
            sel = slice(None) if self.cost_agg == "sum" else slice(-1, None)
            d = self._step_cost(pred_lat[:, sel], pred_prop[:, sel])  # (b, T)
            costs.append(d.sum(1))  # sum over contributing steps (T=1 for "terminal")
            if self._retain_pred:
                lat_keep.append(pred_lat)
                prop_keep.append(pred_prop)
        if self._retain_pred:  # so _capture renders the exact trajectory each candidate was scored on
            self._score_pred_lat = torch.cat(lat_keep, dim=0)    # (N, horizon, V, C, h, w)
            self._score_pred_prop = torch.cat(prop_keep, dim=0)  # (N, horizon, Dp)
        return torch.cat(costs)

    def _step_cost(self, steps_lat: torch.Tensor, steps_prop: torch.Tensor) -> torch.Tensor:
        """Per-step goal cost ``(b, T)`` (lower = better) for the configured objective, over the
        selected predicted steps ``steps_lat (b,T,V,C,h,w)`` / ``steps_prop (b,T,Dp)``:

          - ``latent``: DC-AE latent L2 to the goal.
          - ``rgb``:    decoded per-view mean-abs-error to the goal image.
          - ``reward``: ``1 - r`` where ``r`` is the learned temporal-proximity reward (↑ = closer),
            so minimizing cost maximizes reward.
          - ``blend``:  ``latent_L2 + reward_weight * (1 - r)`` — the latent term keeps a gradient
            far from the goal (where ``r`` saturates), the reward term pulls toward genuine
            mug-relevant proximity. ``reward_weight`` must be scaled to the latent-L2 magnitude
            (tens), since ``1 - r`` is O(1).
          - ``gated``:  per candidate, if its latent L2 is below ``gate_threshold`` use
            ``latent_L2 + gate_bonus`` (``gate_bonus`` is a large negative, so any "close" candidate
            outranks every reward-mode candidate, and among close candidates lower latent wins);
            otherwise use the reward cost ``1 - r`` (which makes mug-relevant progress while latent
            is still far/uninformative). With ``cost_agg="terminal"`` the gate is exactly on the
            terminal latent; with ``"sum"`` it is applied per predicted step.
        """
        if self.distance == "rgb":
            rgb = torch.stack([ae_io.decode_latents(self.aes[v], steps_lat[:, :, v])
                               for v in range(steps_lat.shape[2])], dim=2)  # (b,T,V,3,Hs,Ws)
            return (rgb - self.goal_rgb[:, None]).abs().flatten(2).mean(2)
        lat_d = ((steps_lat - self.goal_lat[:, None]) ** 2).flatten(2).sum(2).sqrt()  # (b,T)
        if self.distance == "latent":
            return lat_d
        rew = self._reward_grid(steps_lat, steps_prop)  # (b,T) learned reward
        if self.distance == "reward":
            return 1.0 - rew
        if self.distance == "gated":
            return torch.where(lat_d < self.gate_threshold, lat_d + self.gate_bonus, 1.0 - rew)
        return lat_d + self.reward_weight * (1.0 - rew)  # blend

    @torch.no_grad()
    def _reward_grid(self, steps_lat: torch.Tensor, steps_prop: torch.Tensor) -> torch.Tensor:
        """Learned reward for each ``(b, T)`` predicted step vs the goal. Feeds RAW latents/proprio
        (the reward model standardizes internally); proprio is passed only when a goal proprio is
        available (the model ignores it if trained ``use_proprio=False``). Chunked by
        ``batch_size`` over the flattened ``b*T`` axis to bound memory (matters for ``cost_agg=sum``)."""
        b, T = steps_lat.shape[:2]
        cur = steps_lat.reshape(b * T, *steps_lat.shape[2:])  # (b*T, V, C, h, w)
        use_prop = self.goal_proprio_vec is not None
        cp = steps_prop.reshape(b * T, -1) if use_prop else None
        out = []
        for j in range(0, cur.shape[0], self.batch_size):
            cl = cur[j : j + self.batch_size]
            m = cl.shape[0]
            gl = self.goal_lat.expand(m, *self.goal_lat.shape[1:])
            cpj = cp[j : j + self.batch_size] if use_prop else None
            gpj = self.goal_proprio_vec.unsqueeze(0).expand(m, -1) if use_prop else None
            out.append(self.reward_model.predict_reward(cl, gl, cpj, gpj))
        return torch.cat(out).reshape(b, T)

    def _initial_mu(self, ctx_lat, ctx_prop) -> torch.Tensor:
        """Normalized ``(horizon, A)`` CEM seed mean. Default: the previous plan shifted by
        ``n_exec`` (warm start), else hold the current pose (latest context proprio) on the first
        replan. Subclasses (e.g. the hybrid controller) override this to seed CEM from another
        policy's proposal."""
        if self._mu_n is not None:
            return self._mu_n
        cur = ctx_prop[0, -1]  # latest context proprio (raw)
        return ((cur - self.act_mean) / self.act_std)[None].repeat(self.horizon, 1)

    def _init_population(self, ctx_lat, ctx_prop):
        """Optional iteration-0 candidate set ``(n_samples, horizon, A)`` normalized, or ``None``
        to use the usual Gaussian draws around the seed. Subclasses (e.g. the hybrid controller)
        override this to seed iter 0 from another policy's independent samples."""
        return None

    @torch.no_grad()
    def plan(self, ctx_lat: torch.Tensor, ctx_prop: torch.Tensor,
             ctx_act: torch.Tensor, iter_hook=None) -> torch.Tensor:
        """One round of CEM given PRE-ENCODED context (no images/sim) -> normalized plan ``mu_n``
        ``(horizon, A)``. ``ctx_lat (1,num_hist,V,C,h,w)``, ``ctx_prop``/``ctx_act (1,num_hist,·)``
        raw. Shared by the closed-loop ``act`` (which encodes images first) and the world-model-only
        distillation generator (which supplies stored latents directly).

        ``iter_hook(it, z, cost)`` (optional) is called each CEM iteration after scoring, with the
        full normalized candidate batch ``z (N,horizon,A)`` and ``cost (N,)`` — the distillation
        generator uses it to capture every iteration's top-1 candidate."""
        self._ctx_lat, self._ctx_prop, self._ctx_act = ctx_lat, ctx_prop, ctx_act
        mu0 = self._initial_mu(ctx_lat, ctx_prop)          # (horizon, A) normalized CEM seed
        init_pop = self._init_population(ctx_lat, ctx_prop)  # iter-0 candidates or None

        objective = lambda z: self._plan_cost(ctx_lat, ctx_prop, ctx_act, z)
        # Capture per-iteration imagined videos for every replan; each replan's videos go in their
        # own replan{NN}/ subdir (see _render_imagined), keyed by self._replan_idx.
        capture = (self._capture if self.save_intermediate and self.intermediate_dir is not None
                   else None)
        if capture is not None or iter_hook is not None:
            def on_iter(it, z, cost):
                if capture is not None:
                    capture(it, z, cost)
                if iter_hook is not None:
                    iter_hook(it, z, cost)
        else:
            on_iter = None
        self._retain_pred = capture is not None  # only the video capture reuses the scored preds
        mu_n = cem_plan(objective, mu0, n_samples=self.n_samples, n_iters=self.n_iters,
                        n_elites=self.n_elites, init_sigma=self.init_sigma_vec,
                        sigma_floor=self.sigma_floor, momentum=self.momentum, smooth=self.smooth,
                        on_iter=on_iter, init_population=init_pop, const_dims=self.noise_const_dims,
                        elite_reduce=self.elite_reduce, pop_reseed=self.pop_reseed)
        self._retain_pred = False
        self._score_pred_lat = self._score_pred_prop = None  # free the retained trajectories

        # Faithful preview of what actually executes (the returned plan) — distinct from the
        # per-candidate iter*_top videos, which show the best *scored* candidate, not the executed
        # elite-mean/best. WM imagination of the exact executed actions. Gate on `capture` (video
        # mode) NOT `on_iter` — the latter is also set by a bare `iter_hook` (sim-free distillation,
        # no AEs), which must not trigger decoding.
        if capture is not None:  # same gate as the capture videos (this replan's subdir)
            self._write_imagined(None, None, mu_n[None], name="executed_plan.mp4")

        # Warm-start for next replan: drop the executed prefix, pad the tail.
        k = min(self.n_exec, self.horizon - 1)
        self._mu_n = torch.cat([mu_n[k:], mu_n[-1:].repeat(k, 1)], dim=0)
        self._replan_idx += 1
        return mu_n

    @torch.no_grad()
    def act(self, history) -> np.ndarray:
        from sim import sim_eval as se  # lazy: keeps `import planning.planner` sim-free (see module note)
        # Subsample the (n_history consecutive) frames at stride `frameskip` -> the num_hist WM
        # context frames, spaced `frameskip` real steps apart and ending at the current frame.
        fs = self.frameskip
        sub = list(history)[::fs]
        assert len(sub) == self.num_hist, (len(sub), self.num_hist, len(history), fs)
        ctx_lat = torch.stack(
            [se.encode_obs(h["raw"], self.aes, self.device, self.image_size, self.jpeg_quality)
             for h in sub], dim=0).unsqueeze(0)  # (1, num_hist, V, C, h, w)
        ctx_prop = torch.from_numpy(np.stack([h["proprio"] for h in sub]))[None].float().to(self.device)
        # Chunked context actions (1, num_hist, fs*A): each WM-step's fs-block is that frame's proxy
        # action (its proprio, ~hold-pose) repeated fs times — consistent with the fs=1 convention
        # and OOD-free (the context actions are already a proxy at eval time).
        ctx_raw = np.stack([h["action"] for h in sub])                       # (num_hist, A)
        ctx_act = np.tile(ctx_raw[:, None, :], (1, fs, 1)).reshape(len(sub), fs * ctx_raw.shape[1])
        ctx_act = torch.from_numpy(ctx_act)[None].float().to(self.device)    # (1, num_hist, fs*A)
        mu_n = self.plan(ctx_lat, ctx_prop, ctx_act)
        return self._denorm(mu_n).cpu().numpy()  # (horizon, A) raw, gripper-clipped

    # ── intermediate (imagined) visualization ─────────────────────────────────
    @torch.no_grad()
    def _capture(self, it: int, z: torch.Tensor, cost: torch.Tensor) -> None:
        """For CEM iteration ``it``: write imagined-rollout videos for the lowest-cost (top
        elite) and the median-cost candidate. Renders each from the *scoring* rollout's retained
        prediction (``_score_pred_*``) so the plotted distances equal the cost that ranked them —
        the WM rollout is stochastic, so a fresh re-roll would show a different (possibly
        order-inverting) distance."""
        order = torch.argsort(cost)
        for tag, idx in (("top", int(order[0])), ("median", int(order[len(order) // 2]))):
            self._render_imagined(it, tag, self._score_pred_lat[idx], self._score_pred_prop[idx])

    @torch.no_grad()
    def _write_imagined(self, it, tag, z_one: torch.Tensor, name: str = None) -> None:
        """Roll a single normalized plan ``(1, horizon, A)`` through the WM (a fresh stochastic
        sample) and render it. Used for candidates not scored in the batched pass (e.g. the hybrid
        controller's BC proposal or the executed plan), which have no retained trajectory to reuse."""
        pred_lat, pred_prop = self._wm_rollout(
            self._ctx_lat, self._ctx_prop, self._ctx_act, self._denorm(z_one))
        self._render_imagined(it, tag, pred_lat[0], pred_prop[0], name=name)

    @torch.no_grad()
    def _render_imagined(self, it, tag, pred_lat: torch.Tensor, pred_prop: torch.Tensor,
                         name: str = None) -> None:
        """Decode one imagined trajectory — ``pred_lat (horizon,V,C,h,w)``, ``pred_prop
        (horizon,Dp)`` — into an mp4 (``name`` or ``iter{it}_{tag}.mp4``): imagined cameras over the
        decoded goal, with predicted proprio/RGB/latent-distance (+reward) plots underneath."""
        from sim import sim_eval as se  # lazy: video path only (keeps import sim-free otherwise)
        from sim.eval_common import save_rollout_video
        metrics = self._traj_metrics(pred_lat, pred_prop)  # latent_dist, proprio_dist, reward
        frames, rerr = [], []
        for t in range(pred_lat.shape[0]):  # horizon//frameskip WM-steps (spaced fs real steps)
            imgs = self._decode_uint8(pred_lat[t])  # imagined cams (decoded), uint8
            frames.append(se._montage(imgs, self.goal_rgb_dec))  # imagined (top) over goal (bottom)
            rerr.append(float(np.mean([np.abs(a.astype(np.float32) - b.astype(np.float32))
                                       for a, b in zip(imgs, self.goal_rgb_dec)])) / 255.0)
        metrics["rgb_err"] = rerr
        # One subdir per replanning round so every round's videos are kept (not overwritten).
        out_dir = self.intermediate_dir / f"replan{self._replan_idx:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        save_rollout_video(frames, metrics, out_dir, fps=self.intermediate_fps,
                           name=name or f"iter{it}_{tag}.mp4")

    @torch.no_grad()
    def _traj_metrics(self, pred_lat: torch.Tensor, pred_prop: torch.Tensor) -> dict:
        """Per-step goal metrics for one imagined trajectory ``pred_lat (horizon,V,C,h,w)`` /
        ``pred_prop (horizon,Dp)`` -> lists of length ``horizon``: ``latent_dist`` (L2), and, when
        available, ``proprio_dist`` (L2) and learned ``reward``. World-model-only (no decode/sim)."""
        out = {"latent_dist": ((pred_lat - self.goal_lat[0]) ** 2).flatten(1).sum(1).sqrt().tolist()}
        if self.goal_proprio_vec is not None:
            out["proprio_dist"] = torch.linalg.norm(pred_prop - self.goal_proprio_vec, dim=1).tolist()
        if self.reward_model is not None:  # learned temporal-proximity reward per step (↑ = closer)
            out["reward"] = self._imagined_reward(pred_lat, pred_prop).tolist()
        return out

    @torch.no_grad()
    def imagined_metrics(self, mu_n: torch.Tensor, return_final: bool = False):
        """Roll a normalized plan ``mu_n (horizon, A)`` through the WM using the context most
        recently set by ``plan()`` (``self._ctx_*``) and return per-state ``{proprio_dist,
        latent_dist, reward}`` lists. The **start** state (current obs, before any action) is
        prepended, so ``metric[0]`` is the true pre-action distance and the series has length
        ``horizon//frameskip + 1``. World-model-only — no decode/sim. Used by the distillation generator.

        ``return_final``: also return the WM-imagined FINAL state ``(lat[-1], prop[-1])`` (raw, i.e.
        the state the plan actually reaches per the WM, ``= pred_lat[0,-1]``/``pred_prop[0,-1]``) — used
        for hindsight goal relabeling in the distillation generator."""
        pred_lat, pred_prop = self._wm_rollout(
            self._ctx_lat, self._ctx_prop, self._ctx_act, self._denorm(mu_n[None]))
        # Prepend the current obs (last context frame) as t=0 so the series starts BEFORE step 1.
        lat = torch.cat([self._ctx_lat[:, -1], pred_lat[0]], dim=0)     # (horizon//fs+1, V, C, h, w)
        prop = torch.cat([self._ctx_prop[:, -1], pred_prop[0]], dim=0)  # (horizon//fs+1, Dp)
        metrics = self._traj_metrics(lat, prop)
        if return_final:
            return metrics, lat[-1], prop[-1]  # imagined final (raw), same rollout as the metrics
        return metrics

    @torch.no_grad()
    def _imagined_reward(self, pred_lat: torch.Tensor, pred_prop: torch.Tensor) -> torch.Tensor:
        """Learned reward per step for one imagined trajectory ``pred_lat (horizon,V,C,h,w)`` /
        ``pred_prop (horizon,Dp)`` -> ``(horizon,)``. Thin wrapper over ``_reward_grid`` (b=1)."""
        return self._reward_grid(pred_lat.unsqueeze(0), pred_prop.unsqueeze(0))[0]
