"""Goal-conditioned diffusion policy (self-contained in ``bc/``).

A standard Diffusion-Policy transformer (Chi et al.) operating on pre-encoded DC-AE
latents. It denoises a chunk of ``action_horizon`` actions conditioned on the current
observation (3 camera latents + proprio), a goal observation (3 camera latents + proprio),
and the diffusion timestep:

  - Conditioning *memory* = current obs tokens + goal obs tokens (cross-attention K/V).
    ``proprio_history`` > 1 feeds the last H proprio frames through the same single token.
    ``use_goal_dt`` adds k (frames to the goal) to the AdaLN conditioning, making the goal
    horizon a commandable input rather than something the policy has to guess.
    ``use_goal=False`` drops the goal half, giving a plain (unconditional) BC policy.
  - Action branch = ``T_a`` noisy-action tokens (Q): self-attention + cross-attention to
    the memory, with the diffusion timestep injected via AdaLN-zero modulation.
  - Trained with ``diffusers.DDPMScheduler`` (epsilon by default); sampled with a
    ``DDIMScheduler`` built from the same config so the two cannot drift.

Observations are either **pre-encoded DC-AE latents** (``latent_shape``, the default) or **raw
camera frames** encoded by a pretrained timm backbone that lives inside the policy
(``image_encoder``, see ``policy/image_encoder.py``) and is trained with it. Both produce a
``(V, C, h, w)`` feature grid, so only the first 1x1 conv differs — the token layout, the
conditioning memory and the whole diffusion head are shared, which is what makes the two
representations comparable. Batches name the two cases differently on purpose
(``cur_latents``/``goal_latents`` vs ``cur_images``/``goal_images``) so a mismatch is an error
rather than a silent misinterpretation.

Latents, proprio, and actions are standardized *inside* the model via non-persistent
buffers from ``norm_stats`` (so stats travel with the checkpoint via ``model_args``);
``norm_stats=None`` makes every normalization an identity, so checkpoints from before
normalization rebuild and run unchanged. ``forward`` consumes raw tensors; ``sample``
returns raw (denormalized) actions.

The chunk is parameterized either as **absolute** joint positions (default, unchanged) or —
with ``action_relative=True`` — as **chunk-anchored offsets**: every step of the chunk is
predicted relative to one anchor, the current proprio (the pose at the chunk's start frame),
so the network only has to produce a displacement from where the arms already are instead of
regressing the absolute pose. Offsets are ~1-2 orders of magnitude smaller than the absolute
spread, so they carry their own standardization (``norm_stats['action_delta_*']``, measured by
the dataset). Either way the *external* contract is identical: ``forward`` takes raw actions and
``sample`` returns raw absolute actions, so downstream inference code needs no change.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from einops import rearrange
from torch import Tensor, nn


class CrossAttnDiTBlock(nn.Module):
    """Pre-LN transformer block: AdaLN-zero self-attention + cross-attention to a fixed
    conditioning memory + AdaLN-zero FFN. The diffusion-timestep embedding drives the
    AdaLN modulation (a global per-sample signal); cross-attention reads the spatial
    obs/goal memory. Self-attention over the action tokens is non-causal (the whole chunk
    is denoised jointly)."""

    def __init__(self, dim: int, heads: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ca = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim), nn.Dropout(dropout),
        )
        # AdaLN-zero: zero-init so each block starts as the identity (modulo norm).
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: Tensor, mem: Tensor, t_emb: Tensor) -> Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            m.unsqueeze(1) for m in self.adaLN(t_emb).chunk(6, dim=-1)
        )
        h = self.norm1(x) * (1 + scale1) + shift1
        x = x + gate1 * self.self_attn(h, h, h, need_weights=False)[0]
        x = x + self.cross_attn(self.norm_ca(x), mem, mem, need_weights=False)[0]
        h = self.norm2(x) * (1 + scale2) + shift2
        x = x + gate2 * self.mlp(h)
        return x


def assert_latent_model_args(model_args: Dict, who: str) -> Dict:
    """Refuse an image-observation checkpoint where only DC-AE latents can be supplied.

    The world-model-coupled pipelines (CEM planner, DPPO, DSRL, the reward critic) read
    ``model_args["latent_shape"]`` and feed the policy stored/imagined latents. For an
    image-observation checkpoint that key is ``None``, which would otherwise surface as
    ``TypeError: 'NoneType' object is not iterable`` somewhere deep in the setup.
    """
    if model_args.get("use_goal_dt"):
        raise NotImplementedError(
            f"{who} supplies no goal distance k, but this checkpoint was trained with "
            f"use_goal_dt=True. Use a checkpoint without k conditioning here."
        )
    if int(model_args.get("proprio_history", 1) or 1) > 1:
        raise NotImplementedError(
            f"{who} supplies a single proprio frame per step, but this checkpoint was trained with "
            f"proprio_history={model_args['proprio_history']}. Use a history-free checkpoint here."
        )
    if model_args.get("image_encoder") is not None or model_args.get("latent_shape") is None:
        name = (model_args.get("image_encoder") or {}).get("name", "?")
        raise NotImplementedError(
            f"{who} needs a DC-AE latent-observation BC policy, but this checkpoint is "
            f"image-observation ({name}). Pixels cannot come from the latent world model — train "
            f"or point at a latent checkpoint instead."
        )
    return model_args


class GoalConditionedDiffusionPolicy(nn.Module):
    def __init__(
        self,
        latent_shape: Optional[Tuple[int, int, int]],  # (C, h, w); None when image_encoder is set
        num_views: int,
        proprio_dim: int,
        action_dim: int,
        action_horizon: int,
        d_model: int = 768,
        depth: int = 12,
        heads: int = 12,
        mlp_dim: int = 3072,
        dropout: float = 0.0,
        num_train_timesteps: int = 100,
        beta_schedule: str = "squaredcos_cap_v2",
        prediction_type: str = "epsilon",
        clip_sample: bool = False,
        num_inference_steps: int = 16,
        use_proprio: bool = True,
        proprio_history: int = 1,
        proprio_history_stride: int = 1,
        use_goal: bool = True,
        use_goal_dt: bool = False,
        action_relative: bool = False,
        absolute_dims: Optional[Sequence[int]] = None,
        image_encoder: Optional[Dict] = None,
        cameras: Optional[Sequence[str]] = None,
        norm_stats: Optional[Dict[str, list]] = None,
    ) -> None:
        super().__init__()
        # Observation representation: stored DC-AE latents, or raw frames through a pretrained
        # backbone. Either way ``(c, h, w)`` below is the per-view feature grid the token layout is
        # built from, so everything after ``patch_embed`` is shared between the two.
        if (latent_shape is None) == (image_encoder is None):
            raise ValueError(
                "pass exactly one of latent_shape (pre-encoded DC-AE latents) or image_encoder "
                "(raw camera frames through a timm backbone), not both/neither."
            )
        if image_encoder is not None:
            from policy.image_encoder import TimmObsEncoder
            self.obs_encoder: Optional[nn.Module] = TimmObsEncoder(**image_encoder)
            c, h, w = self.obs_encoder.feat_shape
            self.latent_shape = None
        else:
            self.obs_encoder = None
            c, h, w = latent_shape
            self.latent_shape = (c, h, w)
        # Training camera order. Recorded so eval can refuse a mismatched order: ``view_embed`` is
        # per-view, so a permutation is a total distribution shift with no shape error.
        self.cameras: Optional[Tuple[str, ...]] = tuple(cameras) if cameras else None
        self.num_views = num_views
        self.proprio_dim = proprio_dim
        self.use_proprio = use_proprio
        # ``proprio_history`` > 1 lets the policy see the last H proprio frames (spaced
        # ``proprio_history_stride`` apart, oldest first) instead of only the current one, which is
        # what disambiguates velocity and direction of travel from a single pose. The H frames are
        # standardized per-dim with the same stats and flattened into the SAME single proprio token,
        # so the conditioning memory length — and therefore the attention cost — is unchanged.
        self.proprio_history = int(proprio_history)
        self.proprio_history_stride = int(proprio_history_stride)
        if self.proprio_history < 1 or self.proprio_history_stride < 1:
            raise ValueError(
                f"proprio_history and proprio_history_stride must be >= 1, got "
                f"{proprio_history} and {proprio_history_stride}."
            )
        # ``use_goal=False`` drops the goal observation entirely: the conditioning memory is the
        # current observation alone, so the policy imitates the marginal demonstrated behaviour at
        # each state instead of being steered toward a goal. Halves the memory length — and, in
        # image mode, halves the frames decoded and pushed through the backbone.
        self.use_goal = use_goal
        # ``use_goal_dt`` additionally conditions on k, the number of frames between the current
        # observation and the goal. Without it the policy must infer urgency from how far away the
        # goal *looks*, and it is trained on a mixture of k ~ U[min_k, max_k] that it cannot tell
        # apart; with it, k becomes a commandable input ("reach this goal in n frames"). k is a
        # global per-sample scalar, so it enters through the AdaLN modulation alongside the
        # diffusion timestep rather than as another memory token.
        self.use_goal_dt = bool(use_goal_dt)
        if self.use_goal_dt and not use_goal:
            raise ValueError(
                "use_goal_dt=True needs use_goal=True: a distance to the goal is meaningless "
                "without a goal."
            )
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.num_inference_steps = num_inference_steps
        num_patches = h * w
        self.num_patches = num_patches

        # ── obs / goal encoder ──────────────────────────────────────────────
        self.patch_embed = nn.Conv2d(c, d_model, kernel_size=1)  # (N,C,h,w) -> (N,d,h,w)
        if use_proprio:
            self.proprio_proj = nn.Linear(proprio_dim * self.proprio_history, d_model)
            if self.proprio_history > 1 and use_goal:
                # The goal is a single target pose, not a trajectory: giving it the H frames
                # *ending* at the goal would hand the policy a snippet of the future it is supposed
                # to produce. So the goal keeps one frame and gets its own narrower projection.
                self.goal_proprio_proj = nn.Linear(proprio_dim, d_model)
        # view code (shared current/goal), spatial code (per patch), role code (cur vs goal).
        self.view_embed = nn.Parameter(torch.randn(1, num_views, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 1, num_patches, d_model) * 0.02)
        self.role_embed = nn.Parameter(torch.randn(2, d_model) * 0.02)  # 0=current, 1=goal
        self.mem_norm = nn.LayerNorm(d_model)

        # ── action branch + time embedding ──────────────────────────────────
        self.action_in = nn.Linear(action_dim, d_model)
        self.action_pos = nn.Parameter(torch.randn(1, action_horizon, d_model) * 0.02)
        self.time_proj = Timesteps(d_model, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_mlp = TimestepEmbedding(d_model, d_model)
        if self.use_goal_dt:
            # Same sinusoidal encoding the diffusion step uses — k is an integer frame count in a
            # comparable range (min_k..max_k, e.g. 15..120), so it needs no rescaling.
            self.k_proj = Timesteps(d_model, flip_sin_to_cos=True, downscale_freq_shift=0)
            self.k_mlp = TimestepEmbedding(d_model, d_model)

        self.blocks = nn.ModuleList(
            CrossAttnDiTBlock(d_model, heads, mlp_dim, dropout) for _ in range(depth)
        )
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, action_dim)

        # ── diffusion schedulers ────────────────────────────────────────────
        self.train_scheduler = DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_schedule=beta_schedule,
            prediction_type=prediction_type,
            clip_sample=clip_sample,
        )
        self.prediction_type = prediction_type

        # ── normalization buffers (non-persistent; None -> identity) ─────────
        self.normalize = norm_stats is not None
        ns = dict(norm_stats) if norm_stats else {}

        def _stat(key: str, numel: int, fill: float) -> Tensor:
            val = ns.get(key)
            if val is None:
                return torch.full((numel,), fill)
            t = torch.as_tensor(val, dtype=torch.float32).reshape(-1)
            if t.numel() != numel:
                raise ValueError(f"norm_stats[{key!r}] has {t.numel()} values, expected {numel}")
            return t

        floor = 1e-2
        buf = lambda name, t: self.register_buffer(name, t, persistent=False)
        if self.obs_encoder is None:
            # Per view+channel DC-AE statistics. In image mode there is no such thing: pixels are
            # standardized by the backbone's own ImageNet constants inside TimmObsEncoder.
            buf("lat_mean", _stat("latent_mean", num_views * c, 0.0).reshape(1, num_views, c, 1, 1))
            buf("lat_std", _stat("latent_std", num_views * c, 1.0).clamp(min=floor).reshape(1, num_views, c, 1, 1))
        elif "latent_mean" in ns:
            raise ValueError(
                "image_encoder is set but norm_stats carries DC-AE 'latent_mean'/'latent_std'. "
                "Those describe stored latents, not pixels — the image dataset must not supply them."
            )
        if use_proprio:
            # (1, 1, Dp): the same per-dim statistics apply to every history frame.
            buf("prop_mean", _stat("proprio_mean", proprio_dim, 0.0).reshape(1, 1, proprio_dim))
            buf("prop_std",
                _stat("proprio_std", proprio_dim, 1.0).clamp(min=floor).reshape(1, 1, proprio_dim))
        buf("act_mean", _stat("action_mean", action_dim, 0.0).reshape(1, 1, action_dim))
        buf("act_std", _stat("action_std", action_dim, 1.0).clamp(min=floor).reshape(1, 1, action_dim))

        # ── action parameterization ─────────────────────────────────────────
        # ``action_relative``: diffuse chunk-anchored offsets from the current proprio instead
        # of absolute joint positions. The anchor is a single pose for the whole chunk (the
        # chunk's start frame), so step k means "where joint j should be, relative to where it
        # is now". ``absolute_dims`` keeps individual dims absolute — e.g. the grippers, whose
        # command is a target opening rather than a displacement, and whose offset from the
        # measured opening depends on the grasped object.
        self.action_relative = bool(action_relative)
        self.absolute_dims = tuple(sorted(int(d) for d in absolute_dims or ()))
        oob = [d for d in self.absolute_dims if not 0 <= d < action_dim]
        if oob:
            raise ValueError(f"absolute_dims {oob} out of range [0, {action_dim}).")
        if self.action_relative:
            if proprio_dim != action_dim:
                raise ValueError(
                    f"action_relative=True anchors each action dim on the matching proprio dim, "
                    f"so it needs proprio_dim == action_dim, got {proprio_dim} != {action_dim}. "
                    f"Pick data.proprio_keys / data.action_keys that describe the same joints in "
                    f"the same order, or set model.action_relative: false."
                )
            if "action_delta_std" not in ns:
                raise ValueError(
                    "action_relative=True needs norm_stats['action_delta_mean'/'action_delta_std'] "
                    "(measured by the dataset via MixedGoalConditionedDataset.action_delta_stats). "
                    "Anchored offsets are far smaller than the absolute spread, so reusing the "
                    "absolute std would bury them under the diffusion noise. Ensure "
                    "model.normalize is true, or set model.action_relative: false."
                )
            rel = torch.ones(action_dim)
            rel[list(self.absolute_dims)] = 0.0
            buf("rel_mask", rel.reshape(1, 1, action_dim).bool())
            buf("dact_mean", _stat("action_delta_mean", action_dim, 0.0).reshape(1, 1, action_dim))
            # Offsets run a small fraction of the absolute spread, so ``floor`` (sized for
            # absolute channels) would clamp ordinary ones; guard degenerate dims two decades lower.
            buf("dact_std", _stat("action_delta_std", action_dim, 1.0)
                .clamp(min=floor * 1e-2).reshape(1, 1, action_dim))

    # ── action parameterization ─────────────────────────────────────────────
    def _require_anchor(self, cur_proprio: Optional[Tensor]) -> None:
        """Fail fast — before the obs encoder — when the chunk anchor is missing."""
        if self.action_relative and cur_proprio is None:
            raise ValueError(
                "action_relative=True needs cur_proprio as the chunk anchor, got None."
            )

    def _anchor(self, cur_proprio: Optional[Tensor]) -> Tensor:
        """The chunk anchor ``(B, 1, Da)``: the current proprio, broadcast over the chunk.

        With a proprio history the anchor is its LAST frame — the pose the chunk starts from —
        not any earlier one.
        """
        self._require_anchor(cur_proprio)
        p = cur_proprio.detach().float()
        if p.dim() == 3:
            p = p[:, -1]                                     # (B, H, Dp) -> current frame
        return p.unsqueeze(1)

    def normalize_actions(self, actions: Tensor, cur_proprio: Optional[Tensor] = None) -> Tensor:
        """Raw actions ``(B, T_a, Da)`` -> the space the model diffuses in.

        The inverse of :meth:`denormalize_actions`, and the single place either direction is
        defined — anything converting between raw actions and the policy's internal space (RL
        wrappers, planners) should go through these rather than the ``act_mean``/``act_std``
        buffers, which describe the *absolute* dims only. ``cur_proprio`` is required in
        relative mode and ignored otherwise."""
        a = actions.float()
        absolute = (a - self.act_mean) / self.act_std
        if not self.action_relative:
            return absolute
        relative = (a - self._anchor(cur_proprio) - self.dact_mean) / self.dact_std
        return torch.where(self.rel_mask, relative, absolute)

    def denormalize_actions(self, state: Tensor, cur_proprio: Optional[Tensor] = None) -> Tensor:
        """Model space ``(B, T_a, Da)`` -> raw absolute actions; inverse of
        :meth:`normalize_actions`."""
        absolute = state * self.act_std + self.act_mean
        if not self.action_relative:
            return absolute
        relative = state * self.dact_std + self.dact_mean + self._anchor(cur_proprio)
        return torch.where(self.rel_mask, relative, absolute)

    # ── observation mode ────────────────────────────────────────────────────
    @property
    def obs_mode(self) -> str:
        """``"image"`` when a vision backbone is attached, else ``"latent"``."""
        return "image" if self.obs_encoder is not None else "latent"

    @property
    def image_size(self) -> Optional[int]:
        return None if self.obs_encoder is None else self.obs_encoder.image_size

    def _check_obs(self, obs: Tensor) -> None:
        """Reject an observation of the wrong representation, with the fix in the message.

        Every path into the network — ``forward``, ``sample``, the planner, the RL wrappers, the
        viewer — funnels through ``_encode_obs``, so one check here covers all of them.
        """
        got = tuple(obs.shape[-3:])
        if self.obs_encoder is not None:
            s = self.obs_encoder.image_size
            if got[0] != 3:
                raise ValueError(
                    f"image-observation policy expected (B,V,3,{s},{s}) camera frames, got "
                    f"{got}. If this came from sim.sim_eval.encode_obs (DC-AE latents), use "
                    f"sim.sim_eval.encode_obs_images instead."
                )
        elif got != self.latent_shape:
            raise ValueError(
                f"latent-observation policy expected (B,V,{self.latent_shape}) DC-AE latents, got "
                f"{got}. Raw camera frames? This checkpoint has no vision backbone — train one "
                f"with model.image_encoder set."
            )

    def _batch_obs(self, batch: Dict[str, Tensor], role: str) -> Tensor:
        key = f"{role}_images" if self.obs_encoder is not None else f"{role}_latents"
        if key not in batch:
            raise KeyError(
                f"{self.obs_mode}-observation policy needs batch[{key!r}], but the batch has "
                f"{sorted(k for k in batch)}. Set data.obs_mode: {self.obs_mode} in the train "
                f"config so the dataset matches the model."
            )
        return batch[key]

    # ── encoding ────────────────────────────────────────────────────────────
    def _encode_obs(self, obs: Tensor, proprio: Optional[Tensor], role: int) -> Tensor:
        """One observation -> (B, V*P [+1], d) tokens. ``obs`` is (B,V,C,h,w) raw DC-AE latents or
        (B,V,3,S,S) raw camera frames, ``proprio`` (B, Dp) raw; all standardized here (pixels
        inside the backbone). The proprio token is appended only when ``use_proprio`` is set
        (otherwise ``proprio`` is ignored -> vision-only policy)."""
        b, v = obs.shape[:2]
        self._check_obs(obs)
        if self.obs_encoder is None:
            obs = (obs - self.lat_mean) / self.lat_std
            flat = rearrange(obs, "b v c h w -> (b v) c h w")
        else:
            flat = self.obs_encoder(rearrange(obs, "b v c h w -> (b v) c h w"))
        vis = self.patch_embed(flat)                       # (b v, d, h, w)
        vis = rearrange(vis, "(b v) d h w -> b v (h w) d", b=b, v=v)
        vis = vis + self.view_embed + self.pos_embed       # (B, V, P, d)
        vis = rearrange(vis, "b v p d -> b (v p) d")
        if self.use_proprio:
            # (B, Dp) or (B, H, Dp) -> one token. The current observation carries the history; the
            # goal is always a single frame (see the constructor).
            prop = proprio.float()
            if prop.dim() == 2:
                prop = prop.unsqueeze(1)                     # (B, 1, Dp)
            prop = (prop - self.prop_mean) / self.prop_std
            proj = (self.proprio_proj if role == 0 or self.proprio_history == 1
                    else self.goal_proprio_proj)
            prop_tok = proj(prop.flatten(1)).unsqueeze(1)     # (B, 1, d)
            tokens = torch.cat([vis, prop_tok], dim=1)       # (B, V*P+1, d)
        else:
            tokens = vis                                     # (B, V*P, d)
        return tokens + self.role_embed[role]

    def _cond_memory(self, cur_lat, cur_prop, goal_lat, goal_prop) -> Tensor:
        """Cross-attention memory: current observation tokens, plus goal tokens when goal-
        conditioned. ``goal_*`` are ignored (and may be ``None``) when ``use_goal=False``."""
        cur = self._encode_obs(cur_lat, cur_prop, role=0)
        if not self.use_goal:
            return self.mem_norm(cur)                        # (B, V*P+1, d)
        goal = self._encode_obs(goal_lat, goal_prop, role=1)
        return self.mem_norm(torch.cat([cur, goal], dim=1))  # (B, 2*(V*P+1), d)

    def _goal_dt_tensor(self, goal_dt, b: int, device) -> Tensor:
        """``goal_dt`` (scalar, ``(B,)`` or ``(B,1)``) -> float ``(B,)`` frames."""
        if goal_dt is None:
            raise ValueError(
                "use_goal_dt=True needs the goal distance k (frames from the current observation "
                "to the goal): pass goal_dt to sample(), or batch['goal_dt'] in forward()."
            )
        k = torch.as_tensor(goal_dt, device=device).float().reshape(-1)
        return k.expand(b) if k.numel() == 1 else k

    def _denoise(self, noisy_actions: Tensor, mem: Tensor, t: Tensor,
                 goal_dt: Optional[Tensor] = None) -> Tensor:
        """Predict the diffusion target (eps / sample / v) for the action chunk.
        ``noisy_actions`` (B, T_a, Da) in normalized space; ``t`` is ``(B,)``. ``goal_dt`` (B,)
        is the distance to the goal in frames, required when ``use_goal_dt`` is set."""
        x = self.action_in(noisy_actions) + self.action_pos
        t_emb = self.time_mlp(self.time_proj(t).to(x.dtype))  # (B, d)
        if self.use_goal_dt:
            k = self._goal_dt_tensor(goal_dt, x.shape[0], x.device)
            t_emb = t_emb + self.k_mlp(self.k_proj(k).to(x.dtype))
        for blk in self.blocks:
            x = blk(x, mem, t_emb)
        return self.head(self.head_norm(x))                   # (B, T_a, Da)

    # ── training ──────────────────────────────────────────────────────────────
    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        self._require_anchor(batch.get("cur_proprio"))
        mem = self._cond_memory(
            self._batch_obs(batch, "cur"), batch.get("cur_proprio"),
            self._batch_obs(batch, "goal") if self.use_goal else None,
            batch.get("goal_proprio"),
        )
        actions = batch["actions"]
        b, dev = actions.shape[0], actions.device

        # Scheduler math (noising + target) in fp32, outside autocast (the s/t-style
        # coefficients are unstable in fp16), mirroring the world model.
        with torch.autocast(device_type=dev.type, enabled=False):
            a0 = self.normalize_actions(actions, batch.get("cur_proprio"))
            t = torch.randint(0, self.train_scheduler.config.num_train_timesteps, (b,), device=dev)
            noise = torch.randn_like(a0)
            noisy = self.train_scheduler.add_noise(a0, noise, t)
            if self.prediction_type == "epsilon":
                target = noise
            elif self.prediction_type == "sample":
                target = a0
            else:  # v_prediction
                target = self.train_scheduler.get_velocity(a0, noise, t)

        # The REALIZED distance g - t (clamped near episode ends), not the k that was drawn.
        pred = self._denoise(noisy, mem, t, batch.get("goal_dt") if self.use_goal_dt else None)
        loss = F.mse_loss(pred.float(), target)
        return {"loss": loss}

    # ── inference ───────────────────────────────────────────────────────────
    @torch.no_grad()
    def sample(
        self,
        cur_latents: Tensor,
        cur_proprio: Optional[Tensor],
        goal_latents: Optional[Tensor] = None,
        goal_proprio: Optional[Tensor] = None,
        num_inference_steps: Optional[int] = None,
        noise: Optional[Tensor] = None,
        goal_dt=None,
    ) -> Tensor:
        """Denoise an action chunk for the given current+goal observation.

        The two observation arguments are DC-AE latents ``(B,V,C,h,w)`` for a latent-mode policy
        and raw camera frames ``(B,V,3,S,S)`` (uint8 or ``[0,1]`` float) for an image-mode one;
        ``_check_obs`` rejects the wrong one. Returns raw
        (denormalized) actions ``(B, T_a, Da)`` — absolute joint positions in both
        parameterizations, so callers are unaffected by ``action_relative``.
        ``cur_proprio``/``goal_proprio`` are ignored when the policy was built with
        ``use_proprio=False`` (may be ``None``) — except that ``action_relative=True`` always
        needs ``cur_proprio``, since it is the chunk anchor. Both goal arguments are likewise
        ignored (and default to ``None``) when the policy was built with ``use_goal=False``, so
        callers that always have a goal to hand need no branch. ``goal_dt`` (a scalar or ``(B,)``
        of frames to the goal) is required when the policy was built with ``use_goal_dt=True`` and
        ignored otherwise.

        ``noise`` (B, T_a, Da) seeds the denoising chain instead of a fresh ``randn``. Since DDIM
        here is deterministic (eta=0), passing it makes ``sample`` a deterministic function of
        (observation, noise) — which is what latent-space steering methods such as DSRL
        (Wagenmaker et al. 2025) act on. Default ``None`` keeps the original behaviour exactly."""
        self._require_anchor(cur_proprio)
        steps = num_inference_steps or self.num_inference_steps
        dev = cur_latents.device
        mem = self._cond_memory(cur_latents, cur_proprio, goal_latents, goal_proprio)
        b = cur_latents.shape[0]

        # DDIM built from the train config so alphas/prediction_type cannot drift.
        scheduler = DDIMScheduler.from_config(self.train_scheduler.config)
        scheduler.set_timesteps(steps, device=dev)
        x = (torch.randn(b, self.action_horizon, self.action_dim, device=dev)
             if noise is None else noise.to(dev))
        for t in scheduler.timesteps:
            model_out = self._denoise(x, mem, t.expand(b),
                                      goal_dt if self.use_goal_dt else None)
            x = scheduler.step(model_out, t, x).prev_sample
        return self.denormalize_actions(x, cur_proprio)
