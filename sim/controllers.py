"""Controllers for the closed-loop sim eval (see ``sim.sim_eval.rollout`` / ``sim.eval_common``).

A controller maps the recent observation history + a fixed goal to an action chunk. It exposes:
  - ``n_history``: how many recent frames of context it consumes,
  - ``reset(goal)``: ``goal = {"lat":(1,V,C,h,w), "proprio":(1,Dp), "rgb":[V imgs]}``,
  - ``act(history) -> (H_a, A) np.float32``: ``history`` = last ``n_history`` obs dicts
    ``{"raw":[V imgs], "proprio":(Dp,), "action":(A,)}`` (oldest first).
"""

from __future__ import annotations

import numpy as np
import torch

from sim import sim_eval as se


class BCController:
    """The goal-conditioned BC diffusion policy as a controller (uses the latest frame only).

    Handles both observation modes: a latent-mode policy gets DC-AE latents encoded from the
    render, an image-mode one gets the raw frames and encodes them with its own backbone. The
    image size comes from the policy in image mode, so a policy trained at another resolution is
    evaluated at that resolution without editing the eval config.
    """

    n_history = 1

    def __init__(self, policy, aes, device, mujoco_cams, image_size: int = 224,
                 jpeg_quality: int = 95, num_inference_steps: int = 16,
                 n_exec: int = 1) -> None:
        self.policy = policy
        # A proprio history of H frames spaced ``stride`` apart spans (H-1)*stride+1 recorded
        # frames, which is what the rollout must bootstrap and keep in its deque.
        self.p_hist = int(getattr(policy, "proprio_history", 1))
        self.p_stride = int(getattr(policy, "proprio_history_stride", 1))
        self.n_history = (self.p_hist - 1) * self.p_stride + 1
        self.aes = aes
        self.device = device
        self.obs_mode = getattr(policy, "obs_mode", "latent")
        if self.obs_mode == "latent" and not aes:
            raise ValueError(
                "a latent-observation policy needs the DC-AEs to encode each render, but none were "
                "loaded (run_eval got need_aes=False). The checkpoint and the eval config disagree."
            )
        self.image_size = int(policy.image_size) if self.obs_mode == "image" else image_size
        self.jpeg_quality = jpeg_quality
        self.num_inference_steps = num_inference_steps
        self.goal_lat = None
        self.goal_proprio = None
        # k-conditioned policy: the goal starts ``goal["dt"]`` frames away and gets ``n_exec``
        # frames closer per replan, which is exactly the (t, g) relationship it was trained on.
        # Floored at 1 rather than allowed to pass the goal, since k <= 0 was never trained.
        self.use_goal_dt = bool(getattr(policy, "use_goal_dt", False))
        self.n_exec = int(n_exec)
        self.goal_dt = None

    def _encode(self, raw_imgs) -> torch.Tensor:
        """Render frames -> the observation tensor this policy consumes, ``(1, V, ...)``."""
        if self.obs_mode == "image":
            obs = se.encode_obs_images(raw_imgs, self.device, self.image_size, self.jpeg_quality)
        else:
            obs = se.encode_obs(raw_imgs, self.aes, self.device, self.image_size, self.jpeg_quality)
        return obs.unsqueeze(0)

    def reset(self, goal: dict) -> None:
        self.goal_dt = goal.get("dt")
        if self.use_goal_dt and self.goal_dt is None:
            raise ValueError(
                "this policy is conditioned on the goal distance k, but the rollout supplied no "
                "goal['dt']. Update the caller to pass it (sim.sim_eval.rollout does)."
            )
        # In image mode the goal is re-derived from the goal frames the rollout already carries,
        # so no AE is needed anywhere on this path.
        # An unconditional policy ignores the goal, so do not spend an encode on it.
        if not getattr(self.policy, "use_goal", True):
            self.goal_lat = None
        elif self.obs_mode == "image":
            self.goal_lat = self._encode(goal["rgb"])
        else:
            self.goal_lat = goal["lat"]
        self.goal_proprio = goal["proprio"]

    def _proprio(self, history) -> torch.Tensor:
        """``(1, Dp)`` current proprio, or ``(1, H, Dp)`` when the policy takes a history.

        ``history`` holds the last ``n_history`` frames oldest-first; the strided subsample ends
        at the newest one. A short deque (only possible at the very start of a rollout) is padded
        with its oldest frame, matching how the dataset clamps at the episode start.
        """
        p = np.asarray([h["proprio"] for h in history], dtype=np.float32)   # (n, Dp)
        if self.p_hist == 1:
            return torch.from_numpy(p[-1])[None].to(self.device)
        idx = np.maximum(len(p) - 1 - np.arange(self.p_hist - 1, -1, -1) * self.p_stride, 0)
        return torch.from_numpy(p[idx])[None].to(self.device)               # (1, H, Dp)

    @torch.no_grad()
    def act(self, history) -> np.ndarray:
        obs = history[-1]
        cur_lat = self._encode(obs["raw"])
        cur_proprio = self._proprio(history)
        chunk = self.policy.sample(cur_lat, cur_proprio, self.goal_lat, self.goal_proprio,
                                   num_inference_steps=self.num_inference_steps,
                                   goal_dt=self.goal_dt if self.use_goal_dt else None)[0]
        if self.use_goal_dt:  # the goal is n_exec frames closer by the next call
            self.goal_dt = max(1, int(self.goal_dt) - self.n_exec)
        return chunk.cpu().numpy()
