"""Hybrid controller: BC proposal + world-model CEM refinement.

The goal-conditioned BC diffusion policy proposes action chunk(s); CEM then refines against the
world model's predicted distance-to-goal. This is a ``CEMPlanner`` whose iteration-0 candidates
come from the BC policy, so it inherits the entire CEM cost / rollout / warm-start / visualization
stack unchanged (including the per-iteration imagined-rollout videos). It also writes the
un-refined BC proposal as an imagined-rollout baseline (``iterBC_proposal.mp4``) for before/after.

Two seeding modes (``bc_population``):
  - False (default): one BC sample is the CEM seed ``mu0``; iter 0 draws a local Gaussian around it.
  - True: iter 0 *is* ``n_samples`` independent BC samples (its spread comes from the BC policy's
    own stochasticity, so ``init_sigma`` is unused on iter 0); elites are the best BC samples and
    later iterations refine as normal CEM.

    MUJOCO_GL=egl python -m planning.run_planning --config configs/planning/mug.yaml --repeats 5
"""

from __future__ import annotations

import torch

from planning.planner import CEMPlanner, _colored_noise


class HybridController(CEMPlanner):
    """``CEMPlanner`` whose candidates are seeded from the BC policy, then refined by CEM."""

    def __init__(self, policy, wm, aes, device, mujoco_cams, gripper_indices, *,
                 num_inference_steps: int = 16, bc_population: bool = False,
                 bc_noise: float = 0.0, bc_noise_left=None, bc_noise_right=None,
                 **cem_kwargs) -> None:
        super().__init__(wm, aes, device, mujoco_cams, gripper_indices, **cem_kwargs)
        self.policy = policy
        # The BC policy only ever conditions on OBSERVED data (the current render and the goal
        # render) -- the world model is used solely to score candidate action sequences, never to
        # produce an observation the policy consumes. So an image-observation policy works here: it
        # just needs those two observations as pixels instead of DC-AE latents. The CEM/WM side
        # stays in latent space regardless, which is why `aes` is still required.
        self.bc_obs_mode = getattr(policy, "obs_mode", "latent")
        self.bc_image_size = int(getattr(policy, "image_size", None) or self.image_size)
        self._cur_raw = None   # this step's rendered frames, for an image-observation policy
        self._goal_raw = None  # the goal's rendered frames, likewise
        self.num_inference_steps = int(num_inference_steps)
        self.bc_population = bool(bc_population)
        # Per-dim exploration noise added to the BC samples forming the iter-0 population, so CEM
        # sees more diversity than the BC policy's own (often tight) stochasticity. In normalized
        # action units; per-arm like init_sigma. 0 -> raw BC samples (previous behavior).
        self.bc_noise_vec = self.per_arm_vec(bc_noise, bc_noise_left, bc_noise_right)  # (A,)
        self.goal_proprio = None  # (1, Dp) tensor the BC policy conditions on

    def reset(self, goal: dict) -> None:
        super().reset(goal)
        # Base keeps goal_proprio_vec as (Dp,); the BC policy wants the (1, Dp) batch tensor.
        self.goal_proprio = goal.get("proprio")
        self._goal_raw = goal.get("rgb")  # pixels for an image-observation BC policy

    def act(self, history):
        """Keep the newest rendered frames so ``_sample_bc`` can condition an image-observation
        policy on pixels; the CEM machinery in ``super().act`` is untouched."""
        self._cur_raw = history[-1]["raw"]
        return super().act(history)

    @torch.no_grad()
    def _bc_obs(self, n: int, ctx_lat):
        """``(cur_obs, goal_obs)`` batched to ``n``, in whatever the BC policy consumes.

        Latent mode reuses the context latents the planner already encoded. Image mode re-encodes
        the SAME renders as pixels -- ``sim_eval.encode_obs_images`` is byte-identical to what the
        image dataset serves, so the policy sees its training distribution.
        """
        if self.bc_obs_mode == "image":
            from sim import sim_eval as se
            if self._cur_raw is None or self._goal_raw is None:
                raise RuntimeError("image-observation BC policy needs the rendered frames; "
                                   "reset(goal with 'rgb') and act(history with 'raw') must run first")
            cur = se.encode_obs_images(self._cur_raw, self.device, self.bc_image_size,
                                       self.jpeg_quality)[None]
            goal = se.encode_obs_images(self._goal_raw, self.device, self.bc_image_size,
                                        self.jpeg_quality)[None]
        else:
            cur, goal = ctx_lat[:, -1], self.goal_lat
        return (cur.expand(n, *cur.shape[1:]).contiguous(),
                goal.expand(n, *goal.shape[1:]).contiguous())

    @torch.no_grad()
    def _sample_bc(self, n: int, ctx_lat, ctx_prop) -> torch.Tensor:
        """Draw ``n`` independent BC action chunks for the current context+goal, reconcile their
        length to the CEM horizon, and normalize into CEM action space -> ``(n, horizon, A)``.

        The BC policy conditions on the latest frame only; batching the (identical) conditioning to
        ``n`` yields ``n`` distinct chunks because DDIM sampling starts from independent noise per
        element. Chunked by ``batch_size`` to bound memory.
        """
        cur_prop = ctx_prop[:, -1]   # (1, Dp)
        chunks = []
        for i in range(0, n, self.batch_size):
            b = min(self.batch_size, n - i)
            cur_obs, goal_obs = self._bc_obs(b, ctx_lat)
            bc = self.policy.sample(
                cur_obs, cur_prop.expand(b, -1).contiguous(), goal_obs,
                self.goal_proprio.expand(b, -1).contiguous(),
                num_inference_steps=self.num_inference_steps)  # (b, T_bc, A) raw
            chunks.append(bc)
        bc_raw = torch.cat(chunks, dim=0)  # (n, T_bc, A)

        T = bc_raw.shape[1]
        if T > self.horizon:
            bc_raw = bc_raw[:, : self.horizon]
        elif T < self.horizon:
            bc_raw = torch.cat([bc_raw, bc_raw[:, -1:].repeat(1, self.horizon - T, 1)], dim=1)
        return (bc_raw - self.act_mean) / self.act_std  # (n, horizon, A) normalized

    @torch.no_grad()
    def _initial_mu(self, ctx_lat, ctx_prop) -> torch.Tensor:
        """CEM seed ``mu0`` = one BC sample (also written as the ``iterBC_proposal.mp4`` baseline).
        In ``bc_population`` mode this only seeds ``mu`` (iter 0 is replaced by ``_init_population``),
        but the single-sample proposal video is still a useful "one BC call" reference."""
        mu0 = self._sample_bc(1, ctx_lat, ctx_prop)[0]  # (horizon, A) normalized
        if self.save_intermediate and self.intermediate_dir is not None:  # this replan's subdir
            self._write_imagined("BC", "proposal", mu0[None])
        return mu0

    @torch.no_grad()
    def _init_population(self, ctx_lat, ctx_prop):
        """When ``bc_population``, iteration 0 is ``n_samples`` independent BC samples (elites taken
        from these); otherwise ``None`` -> the usual local Gaussian around ``mu0``.

        With ``bc_noise > 0`` each BC sample is jittered by (per-arm-scaled, ``smooth``-correlated)
        Gaussian noise so the population explores beyond the BC policy's own — often tight — spread.
        """
        if not self.bc_population:
            return None
        pop = self._sample_bc(self.n_samples, ctx_lat, ctx_prop)  # (n_samples, horizon, A) normalized
        if float(self.bc_noise_vec.max()) > 0:
            # Gripper channels get a single per-plan offset (const over the horizon), not per-step
            # jitter, so the BC grasp command stays coherent — see _colored_noise.
            noise = _colored_noise(self.n_samples, self.horizon, pop.shape[-1],
                                   self.smooth, pop.device, pop.dtype, self.noise_const_dims)
            pop = pop + self.bc_noise_vec * noise  # (A,) broadcasts over (n_samples, horizon, A)
        return pop
