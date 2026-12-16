from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def sigmoid_beta_schedule(
    timesteps: int, start: float = -3, end: float = 3, tau: float = 1
) -> Tensor:
    """Sigmoid noise schedule (https://arxiv.org/abs/2212.11972), good for >64px images."""
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
    v_start = torch.tensor(start / tau).sigmoid()
    v_end = torch.tensor(end / tau).sigmoid()
    alphas_cumprod = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (
        v_end - v_start
    )
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


class DiffusionScheduler(nn.Module):
    """Discrete-time DDPM scheduler with v-prediction.

    A minimal port of the pieces of ``interactive_world_sim``'s ``DDPMScheduler`` that
    the GWM needs: forward noising (``q_sample``), the v-prediction target, the fused-SNR
    loss weighting, and two maps from a v-prediction at level ``t`` to the state at a
    lower level ``s``. Both share one signature and contract — ``t == s`` is the identity
    and ``s == 0`` returns the clean estimate ``x0_hat``:

    - ``ddim_step``: the deterministic DDIM (eta = 0) update (GWM ``variant="ddim"``);
    - ``ctm_from_v``: the Consistency-Trajectory-Model output ``G_theta``, an index-linear
      interpolation between ``x_t`` and ``x0_hat`` (the legacy GWM ``variant="ctm"``).

    All buffers are ``float32``; the math should be run outside autocast (the ``s/t``
    ratio and the small-``t`` coefficients are unstable in fp16).

    Noise-level tensors ``t, s`` are batch-major ``(B, T)`` ``long`` (one level per frame,
    shared across views/patches and the proprio of that frame). They broadcast against any
    state tensor whose first two dims are ``(B, T)``.
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_schedule: str = "sigmoid",
        snr_clip: float = 5.0,
        cum_snr_decay: float = 0.96,
        clip_noise: float = 6.0,
        stabilization_level: int = 15,
    ) -> None:
        super().__init__()
        if beta_schedule != "sigmoid":
            raise ValueError(f"only the sigmoid schedule is supported; got {beta_schedule}")
        self.timesteps = timesteps
        self.snr_clip = snr_clip
        self.cum_snr_decay = cum_snr_decay
        self.clip_noise = clip_noise
        self.stabilization_level = stabilization_level

        betas = sigmoid_beta_schedule(timesteps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0).to(torch.float32)
        snr = alphas_cumprod / (1.0 - alphas_cumprod)

        reg = lambda name, val: self.register_buffer(name, val, persistent=False)
        reg("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        reg("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        reg("snr", snr)
        reg("clipped_snr", snr.clamp(max=snr_clip))

    # ── helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _bcast(x: Tensor, ref: Tensor) -> Tensor:
        """Append singleton dims to a per-frame ``(B, T)`` tensor so it broadcasts against
        a state tensor ``ref`` of shape ``(B, T, ...)``."""
        return x.reshape(*x.shape, *([1] * (ref.ndim - x.ndim)))

    def _extract(self, buf: Tensor, idx: Tensor, ref: Tensor) -> Tensor:
        """Gather ``buf[idx]`` ((B,T) indices), broadcastable against ``ref``."""
        return self._bcast(buf[idx], ref)

    # ── forward noising ─────────────────────────────────────────────────────────
    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        return (
            self._extract(self.sqrt_alphas_cumprod, t, x0) * x0
            + self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0) * noise
        )

    def add_noise_to_t(self, x0: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """Noise ``x0`` to level ``t`` with clamped noise; returns ``(x_t, v_target)`` — the
        v-prediction training pair."""
        noise = torch.randn_like(x0).clamp(-self.clip_noise, self.clip_noise)
        return self.q_sample(x0, t, noise), self.predict_v(x0, t, noise)

    def add_noise_to_t_s(self, x0: Tensor, t: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
        """Noise ``x0`` to levels ``t`` and ``s`` with the *same* clamped noise (CTM targets)."""
        noise = torch.randn_like(x0).clamp(-self.clip_noise, self.clip_noise)
        return self.q_sample(x0, t, noise), self.q_sample(x0, s, noise)

    # ── v-prediction <-> x0 / noise ───────────────────────────────────────────
    def predict_v(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        return (
            self._extract(self.sqrt_alphas_cumprod, t, x0) * noise
            - self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0) * x0
        )

    def predict_start_from_v(self, x_t: Tensor, t: Tensor, v: Tensor) -> Tensor:
        return (
            self._extract(self.sqrt_alphas_cumprod, t, x_t) * x_t
            - self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t) * v
        )

    def predict_noise_from_v(self, x_t: Tensor, t: Tensor, v: Tensor) -> Tensor:
        """``eps_hat = a_t * v + b_t * x_t``. Exact for any ``v`` since ``a_t^2 + b_t^2 = 1``
        (it equals ``(x_t - a_t * x0_hat) / b_t`` without the small-``b_t`` division)."""
        return (
            self._extract(self.sqrt_alphas_cumprod, t, x_t) * v
            + self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t) * x_t
        )

    # ── t -> s maps ───────────────────────────────────────────────────────────
    def ddim_step(self, x_t: Tensor, t: Tensor, s: Tensor, v: Tensor) -> Tensor:
        """Deterministic DDIM (eta = 0) update ``t -> s`` from the v-prediction at ``t``:
        ``x_s = a_s * x0_hat + b_s * eps_hat``. ``t == s`` gives ``x_t`` back (identity), so
        context frames are left untouched.

        Where ``s == 0`` the clean estimate ``x0_hat`` is returned instead: on this
        schedule ``alphas_cumprod[0] < 1`` (level 0 still carries ~1.7% noise), so the
        sampling grid's terminal step lands on ``x0_hat`` — the reference DDIM's
        ``alpha_next = 1`` convention, and the same output as ``ctm_from_v`` at ``s == 0``.
        """
        x0 = self.predict_start_from_v(x_t, t, v)
        x_s = self.q_sample(x0, s, self.predict_noise_from_v(x_t, t, v))
        return torch.where(self._bcast(s == 0, x_t), x0, x_s)

    def ctm_from_v(self, x_t: Tensor, t: Tensor, s: Tensor, v: Tensor) -> Tensor:
        """CTM trajectory output ``G_theta``: the point at level ``s`` reached from ``x_t``.

        ``out = x_t * (s/t) + x0_hat * (1 - s/t)`` where ``x0_hat`` is decoded from ``v``.
        ``t == s`` gives ``out == x_t`` (identity), so context frames are left untouched;
        ``s == 0`` gives ``x0_hat``.
        """
        x_start = self.predict_start_from_v(x_t, t, v)
        ratio = self._bcast(s.float() / t.float(), x_t)
        return x_t * ratio + x_start * (1.0 - ratio)

    # ── loss weighting ──────────────────────────────────────────────────────────
    def get_weights(self, noise_levels: Tensor) -> Tensor:
        """Fused-SNR loss weight for the v-objective. ``noise_levels`` is ``(B, T)``;
        the cumulative SNR accumulates over the frame axis (dim 1)."""
        clipped = self.clipped_snr[noise_levels] / self.snr_clip  # (B, T)
        full = self.snr[noise_levels] / self.snr_clip

        cum = torch.zeros_like(full)
        for i in range(noise_levels.shape[1]):
            if i == 0:
                cum[:, i] = clipped[:, i]
            else:
                cum[:, i] = self.cum_snr_decay * cum[:, i - 1] + (1 - self.cum_snr_decay) * clipped[:, i]
        # shift so frame i sees the cumulative SNR up to i-1
        cum = F.pad(cum[:, :-1], (1, 0), value=0.0)

        clipped_fused = 1 - (1 - cum * self.cum_snr_decay) * (1 - clipped)
        fused = 1 - (1 - cum * self.cum_snr_decay) * (1 - full)
        return clipped_fused * self.snr_clip / (fused * self.snr_clip + 1)
