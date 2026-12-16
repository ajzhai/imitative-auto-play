"""Pretrained vision backbone as the BC policy's observation encoder.

An alternative to the DC-AE latents the policy normally consumes: a standard ImageNet /
self-supervised backbone (any ``timm`` model) run over the recorded camera frames, living *inside*
the policy so it can be fine-tuned end-to-end and so its weights travel in the checkpoint.

The contract with ``policy/model.py`` is one tensor shape: ``(N, 3, S, S)`` images in, ``(N, D, gh, gw)``
features out — exactly what the policy's ``patch_embed`` already consumes from a DC-AE latent — so
nothing downstream of the encoder changes. Conveniently ``resnet18`` at 224 px produces a 7x7 grid,
the same grid the DC-AE produces, and ``token_pool: avg2`` brings a ViT's 14x14 patch grid to 7x7
too, so all variants can be compared at an identical conditioning-token count.

**Every pixel operation lives in ``forward``** — uint8 to float, resize, augmentation, ImageNet
standardization — because eval calls the same ``forward``. Train/eval preprocessing therefore
cannot drift, and augmentation cannot leak into ``sample()``: it is gated on ``self.training``.

Pretrained weights are *never* fetched by the constructor (``pretrained=False`` always); they are
loaded once by ``load_pretrained()`` from ``policy/train.py`` on a fresh run, and afterwards only
ever restored from the checkpoint. So rebuilding a policy at eval time cannot reach the network and
cannot silently paper over missing fine-tuned weights.
"""

from __future__ import annotations

import contextlib
from typing import Dict, Optional, Sequence, Tuple

import timm
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

POOL_MODES = ("none", "avg2", "avg4", "mean")


class ImageAug(nn.Module):
    """Per-sample random-resized-crop + colour jitter on GPU, in ``[0,1]`` space.

    Each row of the batch gets its OWN crop (``torchvision.transforms.v2`` draws one parameter set
    per batch, which would make an augmentation shared by every view and every sample in a step).
    Deliberately geometric-only plus photometric: no horizontal flip, which on a bimanual robot
    would swap the left and right arms and the two wrist cameras while leaving the per-side action
    dimensions untouched.

    Draws from its own generator, never the dataset's RNG, so turning augmentation on cannot shift
    which ``(episode, t, goal)`` samples the run visits.
    """

    def __init__(self, crop_scale: Sequence[float] = (0.9, 1.0),
                 crop_ratio: Sequence[float] = (0.95, 1.05), brightness: float = 0.0,
                 contrast: float = 0.0, saturation: float = 0.0, hue: float = 0.0,
                 seed: int = 1234) -> None:
        super().__init__()
        self.crop_scale = (float(crop_scale[0]), float(crop_scale[1]))
        self.crop_ratio = (float(crop_ratio[0]), float(crop_ratio[1]))
        self.brightness, self.contrast = float(brightness), float(contrast)
        self.saturation, self.hue = float(saturation), float(hue)
        self._seed = int(seed)
        self._gen: Optional[torch.Generator] = None

    def _rand(self, n: int, lo: float, hi: float, device) -> Tensor:
        if self._gen is None or self._gen.device != device:
            self._gen = torch.Generator(device=device)
            self._gen.manual_seed(self._seed)
        return torch.rand(n, device=device, generator=self._gen) * (hi - lo) + lo

    def forward(self, x: Tensor) -> Tensor:
        n, _, h, w = x.shape
        dev = x.device
        if self.crop_scale != (1.0, 1.0):
            # Per-row affine crop: sample an area scale and aspect, then a random offset that keeps
            # the window inside the frame. grid_sample resamples back to the full input size.
            area = self._rand(n, *self.crop_scale, dev)
            logr = torch.log(self._rand(n, *self.crop_ratio, dev))
            sw = torch.sqrt(area * torch.exp(logr)).clamp(max=1.0)
            sh = torch.sqrt(area / torch.exp(logr)).clamp(max=1.0)
            tx = (1.0 - sw) * (2.0 * self._rand(n, 0.0, 1.0, dev) - 1.0)
            ty = (1.0 - sh) * (2.0 * self._rand(n, 0.0, 1.0, dev) - 1.0)
            theta = torch.zeros(n, 2, 3, device=dev, dtype=x.dtype)
            theta[:, 0, 0], theta[:, 0, 2] = sw, tx
            theta[:, 1, 1], theta[:, 1, 2] = sh, ty
            grid = F.affine_grid(theta, (n, x.shape[1], h, w), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        one = lambda: 1.0  # noqa: E731  (placeholder for readability below)
        if self.brightness:
            x = x * self._rand(n, 1 - self.brightness, 1 + self.brightness, dev).view(n, 1, 1, 1)
        if self.contrast:
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - m) * self._rand(n, 1 - self.contrast, 1 + self.contrast, dev).view(n, 1, 1, 1) + m
        if self.saturation:
            luma = (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
            x = (x - luma) * self._rand(n, 1 - self.saturation, 1 + self.saturation, dev).view(n, 1, 1, 1) + luma
        if self.hue:  # small rotation of the RGB cube about the grey axis
            ang = self._rand(n, -self.hue, self.hue, dev) * 2 * torch.pi
            cos, sin = torch.cos(ang).view(n, 1, 1), torch.sin(ang).view(n, 1, 1)
            k = 1.0 / 3.0
            eye = torch.eye(3, device=dev, dtype=x.dtype).expand(n, 3, 3)
            ones = torch.ones(3, 3, device=dev, dtype=x.dtype).expand(n, 3, 3)
            cross = x.new_tensor([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]).expand(n, 3, 3)
            mat = cos * eye + (1 - cos) * k * ones + sin * (k ** 0.5) * cross
            x = torch.einsum("nij,njhw->nihw", mat, x)
        return x.clamp_(0.0, 1.0)


class TimmObsEncoder(nn.Module):
    """A timm backbone mapping camera frames to a spatial feature grid."""

    def __init__(self, name: str, image_size: int = 224, token_pool: str = "none",
                 freeze_encoder: bool = False, grad_checkpointing: bool = False,
                 drop_path_rate: float = 0.0, aug: Optional[Dict] = None) -> None:
        super().__init__()
        if token_pool not in POOL_MODES:
            raise ValueError(f"token_pool must be one of {POOL_MODES}, got {token_pool!r}")
        self.name = str(name)
        self.image_size = int(image_size)
        self.token_pool = str(token_pool)
        self.freeze_encoder = bool(freeze_encoder)

        # pretrained=False, always: see the module docstring. img_size is only accepted by ViT-like
        # models, and it matters — DINOv3's pretrained_cfg says 256 while we feed 224.
        kwargs = dict(pretrained=False, num_classes=0, drop_path_rate=float(drop_path_rate))
        try:
            self.backbone = timm.create_model(self.name, img_size=self.image_size, **kwargs)
        except TypeError:
            self.backbone = timm.create_model(self.name, **kwargs)
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 0))

        cfg = getattr(self.backbone, "pretrained_cfg", {}) or {}
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        # One dry forward discovers the real feature geometry — cheaper and far more reliable than
        # a table of per-architecture shapes, and it validates image_size at the same time.
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            probe = self.backbone.forward_features(torch.zeros(1, 3, self.image_size, self.image_size))
        self.backbone.train(was_training)
        self.raw_shape = self._grid_shape(probe)
        self.feat_shape: Tuple[int, int, int] = self._pooled_shape(*self.raw_shape)

        self.aug = ImageAug(**aug) if aug else None
        if grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)
        if self.freeze_encoder:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

    # ── geometry ────────────────────────────────────────────────────────────
    def _grid_shape(self, feat: Tensor) -> Tuple[int, int, int]:
        if feat.ndim == 4:                      # CNN: (N, D, gh, gw)
            return int(feat.shape[1]), int(feat.shape[2]), int(feat.shape[3])
        if feat.ndim == 3:                      # ViT: (N, prefix + P, D)
            p = int(feat.shape[1]) - self.num_prefix_tokens
            d = int(feat.shape[2])
            side = int(round(p ** 0.5))
            if side * side != p:
                raise ValueError(
                    f"{self.name}: {p} patch tokens (after dropping {self.num_prefix_tokens} prefix "
                    f"tokens) is not a square grid at image_size={self.image_size}. Choose an "
                    f"image_size that is an integer multiple of the patch size."
                )
            return d, side, side
        raise ValueError(f"{self.name}.forward_features returned ndim={feat.ndim}; expected 3 (ViT) "
                         f"or 4 (CNN).")

    def _pooled_shape(self, d: int, gh: int, gw: int) -> Tuple[int, int, int]:
        if self.token_pool == "none":
            return d, gh, gw
        if self.token_pool == "mean":
            return d, 1, 1
        f = 2 if self.token_pool == "avg2" else 4
        if gh % f or gw % f:
            raise ValueError(f"token_pool={self.token_pool!r} needs a grid divisible by {f}, but "
                             f"{self.name} at image_size={self.image_size} gives {gh}x{gw}.")
        return d, gh // f, gw // f

    def _to_grid(self, feat: Tensor) -> Tensor:
        if feat.ndim == 3:
            # Drop CLS + register tokens: they are not spatial, and DINOv3's 4 register tokens in
            # particular carry global scratch state that must not enter the patch grid.
            tok = feat[:, self.num_prefix_tokens:]
            feat = rearrange(tok, "n (gh gw) d -> n d gh gw", gh=self.raw_shape[1])
        if self.token_pool == "mean":
            return feat.mean(dim=(2, 3), keepdim=True)
        if self.token_pool in ("avg2", "avg4"):
            return F.avg_pool2d(feat, 2 if self.token_pool == "avg2" else 4)
        return feat

    # ── weights / modes ─────────────────────────────────────────────────────
    def load_pretrained(self) -> None:
        """Copy ``timm`` pretrained weights in. Called once, from a fresh training run only."""
        try:
            src = timm.create_model(self.name, pretrained=True, num_classes=0)
        except Exception as e:  # offline cache miss is the common one
            raise RuntimeError(
                f"could not fetch pretrained weights for {self.name!r}: {type(e).__name__}: {e}\n"
                f"Cache them once with:\n"
                f"    HF_HUB_OFFLINE=0 python -c \"import timm; "
                f"timm.create_model('{self.name}', pretrained=True)\""
            ) from e
        missing, unexpected = self.backbone.load_state_dict(src.state_dict(), strict=False)
        keep = [k for k in missing if not k.startswith(("head.", "fc."))]
        if keep:
            raise RuntimeError(f"{self.name}: pretrained weights missing {keep[:8]} "
                               f"({len(keep)} tensors) — architecture mismatch.")
        if self.freeze_encoder:
            self.backbone.eval()

    def train(self, mode: bool = True) -> "TimmObsEncoder":
        """Keep a frozen backbone in eval mode.

        ``requires_grad_(False)`` alone does not freeze a CNN: BatchNorm would still normalize by
        batch statistics and keep updating ``running_mean``/``running_var``, and a ViT's DropPath
        would still fire. That matters doubly at eval time, where the policy encodes a batch of one.
        """
        super().train(mode)
        if self.freeze_encoder:
            self.backbone.eval()
        return self

    # ── forward ─────────────────────────────────────────────────────────────
    def forward(self, images: Tensor) -> Tensor:
        """``(N, 3, H, W)`` uint8 or ``[0,1]`` float -> ``(N, D, gh, gw)`` features."""
        x = images.float().div(255.0) if images.dtype == torch.uint8 else images.float()
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = F.interpolate(x, (self.image_size, self.image_size), mode="bicubic",
                              align_corners=False, antialias=True).clamp_(0.0, 1.0)
        if self.training and self.aug is not None:
            x = self.aug(x)
        x = (x - self.mean) / self.std
        ctx = torch.no_grad() if self.freeze_encoder else contextlib.nullcontext()
        with ctx:
            feat = self.backbone.forward_features(x)
        return self._to_grid(feat)
