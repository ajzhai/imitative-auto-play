from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from einops import rearrange
from torch import Tensor, nn

from world_model.diffusion import DiffusionScheduler
from world_model.embeddings import LatentPatchEmbed, TemporalEncoder
from world_model.predictor import CausalAdaLNPredictor


class NoiseLevelEmbed(nn.Module):
    """Per-frame noise-level embedding: sinusoidal features + a 2-layer MLP.

    Input:  ``(B, T)`` integer noise levels.   Output: ``(B, T, out_dim)``.
    """

    def __init__(self, out_dim: int, freq_dim: int = 256, max_period: int = 10000) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )

    def _sinusoidal(self, levels: Tensor) -> Tensor:
        half = self.freq_dim // 2
        exponent = -math.log(self.max_period) * torch.arange(half, device=levels.device) / half
        freqs = torch.exp(exponent)
        args = levels.float()[..., None] * freqs  # (B, T, half)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, levels: Tensor) -> Tensor:
        return self.mlp(self._sinusoidal(levels))


class GenerativeWorldModel(nn.Module):
    """Generative (diffusion) multi-view world model over DC-AE latents.

    The deterministic sibling :class:`MultiViewWorldModel` regresses the next step under
    MSE. GWM instead denoises a window of ``T = num_hist + num_pred`` frames where each
    frame carries its own noise level (diffusion forcing): context frames (the first
    ``num_hist``) get small nonzero levels; future frames (the last ``num_pred``) get high
    levels. The transformer predicts the diffusion ``v`` for every frame, conditioned on the
    per-frame levels (AdaLN-zero). Two variants share everything except the conditioning,
    the loss, and the map from ``v`` to the next lower level:

    - ``variant="ddim"`` (the default for new training runs): standard v-prediction
      diffusion. The network sees the current level ``t`` only, the loss is the
      fused-SNR-weighted MSE on ``v``, and sampling is deterministic DDIM
      (:meth:`DiffusionScheduler.ddim_step`).
    - ``variant="ctm"`` (the constructor default, so checkpoints predating ``variant``
      rebuild unchanged): the Consistency-Trajectory-Model strategy of
      ``interactive_world_sim``. The network also sees a target level ``s``; the CTM map
      ``G_theta`` (:meth:`DiffusionScheduler.ctm_from_v`) turns ``v`` into the trajectory
      point at level ``s``, which is regressed onto the same-noise sample at ``s`` (plus a
      second hop to level 0 with ``sampling_strategy="uniform"``).

    Proprio is part of the diffused state, exactly as in the deterministic model — it is
    concatenated into the token and predicted by a v-head, sharing each frame's single
    noise level with that frame's image latents.

    Forward consumes a batch of pre-encoded latent sequences (same layout as the
    deterministic model):
        ``latents``: ``(B, T, V, C, h, w)``     ``proprio``: ``(B, T, proprio_dim)``
        ``action`` : ``(B, T, effective_action_dim)``
    """

    def __init__(
        self,
        latent_shape: Tuple[int, int, int],  # (C, h, w)
        num_views: int,
        proprio_dim: int,
        effective_action_dim: int,
        num_hist: int,
        num_pred: int,
        visual_dim: int = 256,
        proprio_emb_dim: int = 64,
        action_cond_dim: int = 128,
        noise_emb_dim: int = 128,
        patch: int = 1,
        depth: int = 8,
        heads: int = 8,
        mlp_dim: int = 1024,
        dropout: float = 0.0,
        proprio_weight: float = 1.0,
        variant: str = "ctm",
        timesteps: int = 1000,
        beta_schedule: str = "sigmoid",
        snr_clip: float = 5.0,
        cum_snr_decay: float = 0.96,
        clip_noise: float = 6.0,
        stabilization_level: int = 15,
        prev_frame_noise_scale: float = 0.1,
        dyn_infer_steps: int = 1,
        sampling_strategy: str = "uniform",
        last_frame_loss_only: bool = False,
        noise_context_at_inference: bool = True,
        proprio_delta: bool = False,
        norm_stats: Optional[Dict[str, list]] = None,
    ) -> None:
        super().__init__()
        c, h, w = latent_shape
        if h % patch != 0 or w % patch != 0:
            raise ValueError(f"latent grid {(h, w)} not divisible by patch {patch}")
        if variant not in ("ctm", "ddim"):
            raise ValueError(f"variant must be 'ctm' or 'ddim', got {variant!r}")
        if variant == "ctm" and noise_emb_dim % 2 != 0:
            raise ValueError("noise_emb_dim must be even for variant='ctm' (split between t and s)")
        if sampling_strategy not in ("uniform", "terminal_only"):
            raise ValueError(
                f"sampling_strategy must be 'uniform' or 'terminal_only', got {sampling_strategy!r}"
            )

        self.latent_channels = c
        self.latent_hw = (h, w)
        self.num_views = num_views
        self.proprio_dim = proprio_dim
        self.num_hist = num_hist
        self.num_pred = num_pred
        self.num_frames = num_hist + num_pred
        self.patch = patch
        self.proprio_weight = proprio_weight
        self.variant = variant
        self.timesteps = timesteps
        self.prev_frame_noise_scale = prev_frame_noise_scale
        self.dyn_infer_steps = dyn_infer_steps
        self.sampling_strategy = sampling_strategy
        self.last_frame_loss_only = last_frame_loss_only
        self.noise_context_at_inference = noise_context_at_inference

        self.grid_hw = (h // patch, w // patch)
        num_patches = self.grid_hw[0] * self.grid_hw[1]
        self.num_patches = num_patches
        token_dim = visual_dim + proprio_emb_dim
        self.token_dim = token_dim

        self.patch_embed = LatentPatchEmbed(c, visual_dim, patch=patch)
        self.proprio_encoder = TemporalEncoder(proprio_dim, proprio_emb_dim)
        self.action_encoder = TemporalEncoder(effective_action_dim, action_cond_dim)
        # Per-frame noise-level conditioning. CTM embeds the current (t) and target (s)
        # levels at half width each and concatenates them; DDIM embeds t alone at full
        # width, so the predictor's cond_dim is the same for both variants.
        self.noise_encoder = NoiseLevelEmbed(noise_emb_dim // 2 if variant == "ctm" else noise_emb_dim)

        # Per-timestep per-view learnable embedding, sized to the full T-frame window
        # (broadcast across patches), plus a spatial positional embedding over the P
        # patches (broadcast across frames and views). Patch-embedding is a convolution,
        # so without the latter the P spatial tokens would be indistinguishable to the
        # permutation-equivariant attention — critical here since future frames are
        # sampled from pure noise and carry no content to anchor their grid position.
        self.tv_embed = nn.Parameter(
            torch.randn(1, self.num_frames, num_views, 1, token_dim) * 0.02
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 1, 1, num_patches, token_dim) * 0.02)

        # With the delta parameterization the tokens carry only relative proprio, so the
        # anchor frame is supplied as conditioning to keep absolute pose available.
        self.ref_encoder = TemporalEncoder(proprio_dim, proprio_emb_dim) if proprio_delta else None
        self.predictor = CausalAdaLNPredictor(
            dim=token_dim,
            cond_dim=action_cond_dim + noise_emb_dim + (proprio_emb_dim if proprio_delta else 0),
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )

        # v-prediction heads (latents unpatchified; proprio pooled over views+patches).
        self.visual_norm = nn.LayerNorm(token_dim)
        self.visual_head = nn.Linear(token_dim, c * patch * patch)
        self.proprio_norm = nn.LayerNorm(token_dim)
        self.proprio_head = nn.Linear(token_dim, proprio_dim)

        # Normalization stats (dataset's ``norm_stats`` dict; identity when None, so
        # checkpoints predating normalization behave exactly as before). The model
        # normalizes at its public boundaries: ``forward`` consumes raw batches and
        # diffuses in normalized space; ``rollout`` takes/returns raw-scale tensors.
        # Buffers are non-persistent — stats travel via model_args, keeping old and
        # new state_dicts mutually loadable; stds floored against near-constant dims.
        ns = dict(norm_stats) if norm_stats else {}

        def _stat(key: str, numel: int, fill: float) -> Tensor:
            val = ns.get(key)
            if val is None:
                return torch.full((numel,), fill)
            t = torch.as_tensor(val, dtype=torch.float32).reshape(-1)
            if t.numel() != numel:
                raise ValueError(f"norm_stats[{key!r}] has {t.numel()} values, expected {numel}")
            return t

        std_floor = 1e-2
        buf = lambda name, t: self.register_buffer(name, t, persistent=False)
        buf("lat_mean", _stat("latent_mean", num_views * c, 0.0).reshape(1, 1, num_views, c, 1, 1))
        buf("lat_std", _stat("latent_std", num_views * c, 1.0).clamp(min=std_floor).reshape(1, 1, num_views, c, 1, 1))
        buf("prop_mean", _stat("proprio_mean", proprio_dim, 0.0).reshape(1, 1, proprio_dim))
        buf("prop_std", _stat("proprio_std", proprio_dim, 1.0).clamp(min=std_floor).reshape(1, 1, proprio_dim))
        # Delta parameterization: the diffused proprio state is the (standardized) offset
        # from the last context frame rather than the absolute pose, so "unchanged" is the
        # zero-output prior instead of a value that must be memorized. The delta scale is
        # ~1/25 of the absolute spread, so its own stats are required — falling back to
        # unit std would leave the signal buried under the diffusion noise.
        self.proprio_delta = proprio_delta
        if proprio_delta and "proprio_delta_std" not in ns:
            raise ValueError(
                "proprio_delta=True needs norm_stats['proprio_delta_mean'/'proprio_delta_std'] "
                "(supplied by the dataset). Rebuild the datasets or set proprio_delta=False."
            )
        # In delta space the per-channel std is measured on the raw stream, so convert it
        # to the normalized units the model diffuses in (divide by the absolute std).
        d_mean = _stat("proprio_delta_mean", proprio_dim, 0.0).reshape(1, 1, proprio_dim)
        d_std = _stat("proprio_delta_std", proprio_dim, 1.0).reshape(1, 1, proprio_dim)
        # One-step deltas run 1-4% of the absolute spread, so ``std_floor`` (sized for
        # absolute channels) would clamp ordinary ones and under-scale them; guard against
        # genuinely degenerate channels with a floor two decades lower.
        buf("dprop_mean", d_mean / self.prop_std)
        buf("dprop_std", (d_std / self.prop_std).clamp(min=std_floor * 1e-2))
        buf("act_mean", _stat("action_mean", effective_action_dim, 0.0).reshape(1, 1, effective_action_dim))
        buf("act_std", _stat("action_std", effective_action_dim, 1.0).clamp(min=std_floor).reshape(1, 1, effective_action_dim))

        self.scheduler = DiffusionScheduler(
            timesteps=timesteps,
            beta_schedule=beta_schedule,
            snr_clip=snr_clip,
            cum_snr_decay=cum_snr_decay,
            clip_noise=clip_noise,
            stabilization_level=stabilization_level,
        )

        # Block-causal-by-timestep mask over the flattened (T, V, P) sequence:
        # a frame attends to itself and all earlier frames (all views, all patches).
        # True = disallowed (nn.MultiheadAttention convention).
        t_idx = torch.arange(self.num_frames).repeat_interleave(num_views * num_patches)
        attn_mask = t_idx[None, :] > t_idx[:, None]
        self.register_buffer("attn_mask", attn_mask, persistent=False)

    # ── proprio state parameterization ────────────────────────────────────────
    def _proprio_ref(self, proprio: Tensor) -> Optional[Tensor]:
        """The delta anchor: the (clean, normalized) proprio of the last context frame,
        ``(B, 1, Dp)``. ``None`` when the absolute parameterization is in use."""
        return proprio[:, self.num_hist - 1 : self.num_hist] if self.proprio_delta else None

    def _to_proprio_state(self, proprio: Tensor, p_ref: Optional[Tensor]) -> Tensor:
        """Normalized absolute proprio -> the state the model diffuses."""
        if not self.proprio_delta:
            return proprio
        return (proprio - p_ref - self.dprop_mean) / self.dprop_std

    def _from_proprio_state(self, state: Tensor, p_ref: Optional[Tensor]) -> Tensor:
        """Inverse of :meth:`_to_proprio_state` (back to normalized absolute proprio)."""
        if not self.proprio_delta:
            return state
        return state * self.dprop_std + self.dprop_mean + p_ref

    # ── network ───────────────────────────────────────────────────────────────
    def _encode_and_predict_v(
        self, latents: Tensor, proprio: Tensor, action: Tensor, levels: Tuple[Tensor, ...],
        p_ref: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Run the transformer over a noisy ``T``-frame window and predict ``v``.

        Inputs are the (noisy) state at level ``t`` plus ``levels``, the per-frame ``(B, T)``
        noise levels the variant conditions on: ``(t, s)`` for CTM, ``(t,)`` for DDIM (the
        encoder width is chosen in ``__init__`` to match). ``proprio`` is the diffused
        proprio state (absolute or delta, per ``proprio_delta``) and ``p_ref`` its anchor,
        conditioned on when delta is used.
        Returns ``(v_latents (B,T,V,C,h,w), v_proprio (B,T,proprio_dim))``.
        """
        b, tt, v = latents.shape[:3]
        flat = rearrange(latents, "b t v c h w -> (b t v) c h w")
        visual = self.patch_embed(flat)  # (b t v, P, visual_dim)
        visual = rearrange(visual, "(b t v) p d -> b t v p d", b=b, t=tt, v=v)

        proprio_emb = self.proprio_encoder(proprio)  # (B, T, proprio_emb_dim)
        proprio_emb = proprio_emb[:, :, None, None, :].expand(-1, -1, v, self.num_patches, -1)

        tokens = torch.cat([visual, proprio_emb], dim=-1) + self.tv_embed + self.pos_embed  # (B,T,V,P,D)

        # Per-frame conditioning: action + noise level(s), plus the delta anchor (same for
        # every frame) when the delta parameterization is on.
        parts = [self.action_encoder(action), *(self.noise_encoder(l) for l in levels)]
        if self.proprio_delta:
            parts.append(self.ref_encoder(p_ref).expand(-1, tt, -1))
        cond = torch.cat(parts, dim=-1)  # (B, T, cond_dim)

        x = rearrange(tokens, "b t v p d -> b (t v p) d")
        x = self.predictor(x, cond, self.attn_mask)
        out = rearrange(
            x, "b (t v p) d -> b t v p d", t=tt, v=self.num_views, p=self.num_patches
        )

        gh, gw = self.grid_hw
        v_patches = self.visual_head(self.visual_norm(out))  # (B,T,V,P, C*patch*patch)
        v_latents = rearrange(
            v_patches,
            "b t v (gh gw) (c ph pw) -> b t v c (gh ph) (gw pw)",
            gh=gh, gw=gw, ph=self.patch, pw=self.patch, c=self.latent_channels,
        )
        v_proprio = self.proprio_head(self.proprio_norm(out.mean(dim=(2, 3))))  # (B,T,Dp)
        return v_latents, v_proprio

    def _sample_noise_levels(self, b: int, device: torch.device) -> Tuple[Tensor, Tensor]:
        """Per-frame noise levels ``(B, T)``: context frames small with ``t == s``, in
        ``[1, timesteps * prev_frame_noise_scale)``; future-frame levels depend on
        ``sampling_strategy``:

        - ``"uniform"``: ``last_t in [lo, timesteps)`` (``lo = 2`` for CTM, so that
          ``last_s in [1, last_t)`` is non-empty; ``lo = 0`` for DDIM);
        - ``"terminal_only"``: ``(last_t, last_s)`` drawn uniformly from the adjacent
          transitions of the ``dyn_infer_steps``-step inference grid of
          ``_sample_window``, so training covers exactly the levels/jumps inference uses
          (the sole transition ``(timesteps - 1, 0)`` when ``dyn_infer_steps == 1``).

        ``s`` is the CTM target level; the DDIM variant conditions on and regresses at
        ``t`` only and ignores ``s``.
        """
        hi = max(2, int(self.timesteps * self.prev_frame_noise_scale))
        ctx = torch.randint(1, hi, (b, self.num_hist), device=device)
        if self.sampling_strategy == "terminal_only":
            sched = torch.linspace(
                self.timesteps - 1, 0, self.dyn_infer_steps + 1, device=device
            ).long()
            idx = torch.randint(0, self.dyn_infer_steps, (b, self.num_pred), device=device)
            last_t = sched[idx]
            last_s = sched[idx + 1]
        else:
            lo = 2 if self.variant == "ctm" else 0
            last_t = torch.randint(lo, self.timesteps, (b, self.num_pred), device=device)
            last_s = (torch.rand(b, self.num_pred, device=device) * (last_t - 1)).long() + 1
        t = torch.cat([ctx, last_t], dim=1).long()
        s = torch.cat([ctx, last_s], dim=1).long()
        return t, s

    def _weighted_frame_loss(
        self, w: Tensor, lat_pred: Tensor, lat_tgt: Tensor, prop_pred: Tensor, prop_tgt: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Per-frame MSE (mean over ``V, C, h, w`` / over ``Dp``) -> ``(B, T)``, weighted by
        ``w`` ``(B, T)`` and reduced to scalars. With ``last_frame_loss_only`` the context
        frames are sliced off first (the mean then runs over the ``num_pred`` future frames
        only, as in the reference)."""
        lat_se = (lat_pred - lat_tgt).pow(2).mean(dim=(2, 3, 4, 5))  # (B, T)
        prop_se = (prop_pred - prop_tgt).pow(2).mean(dim=2)          # (B, T)
        if self.last_frame_loss_only:
            h = self.num_hist
            w, lat_se, prop_se = w[:, h:], lat_se[:, h:], prop_se[:, h:]
        return (w * lat_se).mean(), (w * prop_se).mean()

    # ── training ──────────────────────────────────────────────────────────────
    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        latents = (batch["latents"][:, : self.num_frames] - self.lat_mean) / self.lat_std
        proprio = (batch["proprio"][:, : self.num_frames] - self.prop_mean) / self.prop_std
        action = (batch["action"][:, : self.num_frames] - self.act_mean) / self.act_std
        b, dev = latents.shape[0], latents.device
        # The diffused proprio state: absolute, or the offset from the last context frame.
        p_ref = self._proprio_ref(proprio)
        proprio = self._to_proprio_state(proprio, p_ref)

        t, s = self._sample_noise_levels(b, dev)
        if self.variant == "ctm":
            visual_loss, proprio_loss = self._ctm_loss(latents, proprio, action, t, s, p_ref)
        else:
            visual_loss, proprio_loss = self._ddim_loss(latents, proprio, action, t, p_ref)
        loss = visual_loss + self.proprio_weight * proprio_loss
        return {"loss": loss, "visual_loss": visual_loss, "proprio_loss": proprio_loss}

    def _ddim_loss(
        self, latents: Tensor, proprio: Tensor, action: Tensor, t: Tensor, p_ref: Optional[Tensor]
    ) -> Tuple[Tensor, Tensor]:
        """Standard v-prediction: noise every frame to its level ``t`` and regress
        ``v = a_t * eps - b_t * x0`` under the fused-SNR weights. Single hop, no ``s``."""
        sch, dev = self.scheduler, latents.device
        with torch.autocast(device_type=dev.type, enabled=False):
            lat_t, lat_v = sch.add_noise_to_t(latents.float(), t)
            prop_t, prop_v = sch.add_noise_to_t(proprio.float(), t)
        v_lat, v_prop = self._encode_and_predict_v(lat_t, prop_t, action, (t,), p_ref)
        with torch.autocast(device_type=dev.type, enabled=False):
            return self._weighted_frame_loss(
                sch.get_weights(t), v_lat.float(), lat_v, v_prop.float(), prop_v
            )

    def _ctm_loss(
        self, latents: Tensor, proprio: Tensor, action: Tensor, t: Tensor, s: Tensor,
        p_ref: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        """CTM: noise to ``t`` and ``s`` with the same noise and regress ``G_theta(x_t; t->s)``
        onto ``x_s``. Second hop ("loss_u" in interactive_world_sim): denoise the level-s
        state all the way to 0 against the clean targets, so the terminal jump of multi-step
        inference is supervised (context frames get a small-noise->clean signal too).
        Uniform-only: it needs s >= 1 everywhere, and terminal_only already trains every
        inference transition — including the terminal jump to 0 — via the first hop."""
        dev = latents.device
        with torch.autocast(device_type=dev.type, enabled=False):
            lat_t, lat_s = self.scheduler.add_noise_to_t_s(latents.float(), t, s)
            prop_t, prop_s = self.scheduler.add_noise_to_t_s(proprio.float(), t, s)
        visual_loss, proprio_loss = self._ctm_hop(lat_t, prop_t, action, t, s, p_ref, lat_s, prop_s)
        if self.sampling_strategy == "uniform":
            u = torch.zeros_like(s)
            vis_u, pro_u = self._ctm_hop(
                lat_s, prop_s, action, s, u, p_ref, latents.float(), proprio.float()
            )
            visual_loss, proprio_loss = visual_loss + vis_u, proprio_loss + pro_u
        return visual_loss, proprio_loss

    def _ctm_hop(
        self, lat_x: Tensor, prop_x: Tensor, action: Tensor, t: Tensor, s: Tensor,
        p_ref: Optional[Tensor], lat_tgt: Tensor, prop_tgt: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """One CTM hop ``t -> s``: predict ``v`` at level ``t``, map it with ``ctm_from_v``,
        weighted MSE against the level-``s`` targets."""
        sch, dev = self.scheduler, lat_x.device
        v_lat, v_prop = self._encode_and_predict_v(lat_x, prop_x, action, (t, s), p_ref)
        with torch.autocast(device_type=dev.type, enabled=False):
            pred_lat = sch.ctm_from_v(lat_x, t, s, v_lat.float())
            pred_prop = sch.ctm_from_v(prop_x, t, s, v_prop.float())
            return self._weighted_frame_loss(sch.get_weights(t), pred_lat, lat_tgt, pred_prop, prop_tgt)

    # ── inference ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _sample_window(
        self, ctx_lat: Tensor, ctx_prop: Tensor, action: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Denoise ``num_pred`` future frames given ``num_hist`` clean context frames.

        ``action`` is ``(B, T, A)`` for the full window. Context frames are held at
        ``stabilization_level`` (``t == s``); future frames are denoised from clamped
        noise over ``dyn_infer_steps`` along ``linspace(timesteps-1, 0)`` with the
        variant's step map (:meth:`_denoise_step`). A DDIM model trained with
        ``sampling_strategy="uniform"`` accepts any step count; a ``terminal_only`` model
        (either variant) was only trained on its own grid.

        With ``noise_context_at_inference`` the context is ``q_sample``-noised to
        ``stabilization_level`` so its input distribution matches training, where
        context frames are actually noised at their claimed level; otherwise the
        model sees clean frames labeled as noisy.
        """
        b, dev = ctx_lat.shape[0], ctx_lat.device
        H, P, sch = self.num_hist, self.num_pred, self.scheduler
        clip = sch.clip_noise

        # The anchor is taken from the CLEAN context (it conditions the model and inverts
        # the state at the end), so it is captured before any context noising.
        p_ref = self._proprio_ref(ctx_prop)
        ctx_prop = self._to_proprio_state(ctx_prop, p_ref)

        ctx_level = torch.full((b, H), sch.stabilization_level, device=dev, dtype=torch.long)
        if self.noise_context_at_inference:
            ctx_lat = sch.q_sample(
                ctx_lat, ctx_level, torch.randn_like(ctx_lat).clamp(-clip, clip)
            )
            ctx_prop = sch.q_sample(
                ctx_prop, ctx_level, torch.randn_like(ctx_prop).clamp(-clip, clip)
            )

        lat = torch.cat(
            [ctx_lat, torch.randn(b, P, self.num_views, self.latent_channels,
                                  *self.latent_hw, device=dev).clamp(-clip, clip)], dim=1)
        prop = torch.cat(
            [ctx_prop, torch.randn(b, P, self.proprio_dim, device=dev).clamp(-clip, clip)], dim=1)

        sched = torch.linspace(self.timesteps - 1, 0, self.dyn_infer_steps + 1, device=dev)
        for i in range(self.dyn_infer_steps):
            t_fut = torch.full((b, P), int(sched[i]), device=dev, dtype=torch.long)
            s_fut = torch.full((b, P), int(sched[i + 1]), device=dev, dtype=torch.long)
            t = torch.cat([ctx_level, t_fut], dim=1)
            s = torch.cat([ctx_level, s_fut], dim=1)
            new_lat, new_prop = self._denoise_step(lat, prop, action, t, s, p_ref)
            lat = torch.cat([ctx_lat, new_lat[:, H:]], dim=1)
            prop = torch.cat([ctx_prop, new_prop[:, H:]], dim=1)
        # Back to normalized absolute proprio, so the rollout buffer/feedback is unchanged.
        return lat[:, H:], self._from_proprio_state(prop[:, H:], p_ref)

    def _denoise_step(
        self, lat: Tensor, prop: Tensor, action: Tensor, t: Tensor, s: Tensor,
        p_ref: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        """One ``t -> s`` transition of the whole window with the variant's step map. Both
        maps are the identity where ``t == s`` (context frames) and return the clean
        estimate ``x0_hat`` where ``s == 0`` (the grid's last step)."""
        if self.variant == "ctm":
            v_lat, v_prop = self._encode_and_predict_v(lat, prop, action, (t, s), p_ref)
            step = self.scheduler.ctm_from_v
        else:
            v_lat, v_prop = self._encode_and_predict_v(lat, prop, action, (t,), p_ref)
            step = self.scheduler.ddim_step
        with torch.autocast(device_type=lat.device.type, enabled=False):
            return step(lat, t, s, v_lat.float()), step(prop, t, s, v_prop.float())

    @torch.no_grad()
    def rollout(
        self, latents: Tensor, proprio: Tensor, action: Tensor, horizon: int
    ) -> Tuple[Tensor, Tensor]:
        """Open-loop autoregressive sampling in latent space.

        Starting from ``num_hist`` context frames, generate ``horizon`` future frames
        ``num_pred`` at a time, feeding samples back as context. ``action`` must cover
        the context + rolled-out frames (``>= num_hist + horizon`` steps).

        Returns ``(pred_latents (B, horizon, V, C, h, w), pred_proprio (B, horizon, Dp))``.
        """
        H, P = self.num_hist, self.num_pred
        if latents.shape[1] != H or proprio.shape[1] != H:
            raise ValueError(f"context must have exactly num_hist={H} steps.")
        need = H + horizon
        if action.shape[1] < need:
            raise ValueError(f"need >= {need} action steps for horizon={horizon}, got {action.shape[1]}.")

        # Raw in, raw out: the loop below (context feedback included) runs entirely in
        # normalized space — the space the model was trained in.
        latents = (latents - self.lat_mean) / self.lat_std
        proprio = (proprio - self.prop_mean) / self.prop_std
        action = (action - self.act_mean) / self.act_std

        lat_buf, prop_buf = latents, proprio
        out_lat, out_prop = [], []
        produced, start = 0, 0
        while produced < horizon:
            new_lat, new_prop = self._sample_window(
                lat_buf[:, -H:], prop_buf[:, -H:], action[:, start : start + H + P]
            )
            out_lat.append(new_lat)
            out_prop.append(new_prop)
            lat_buf = torch.cat([lat_buf, new_lat], dim=1)
            prop_buf = torch.cat([prop_buf, new_prop], dim=1)
            produced += P
            start += P
        return (
            torch.cat(out_lat, dim=1)[:, :horizon] * self.lat_std + self.lat_mean,
            torch.cat(out_prop, dim=1)[:, :horizon] * self.prop_std + self.prop_mean,
        )
