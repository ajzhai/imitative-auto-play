"""Load a trained BC diffusion policy (IAP or task policy) from its checkpoint.

From the original ``bc/eval_policy.py``; its closed-loop BC evaluation entry point is not part of
this release.
"""

from __future__ import annotations

import os
from typing import Optional

# Rebuilding an image-observation policy must never hit the network: its backbone is created with
# pretrained=False and filled from the checkpoint. Belt and braces for anything timm might try.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from policy.model import GoalConditionedDiffusionPolicy


def load_policy(checkpoint: str, device: torch.device,
                expect_obs_mode: Optional[str] = None) -> GoalConditionedDiffusionPolicy:
    """Rebuild a policy from its checkpoint's ``model_args`` and load its weights.

    ``expect_obs_mode`` (``"latent"``/``"image"``) rejects a checkpoint of the other observation
    mode up front, which is how the world-model-coupled entrypoints (planner, distillation, WM
    visualizations) refuse an image-observation policy: they can only supply DC-AE latents.
    ``None`` accepts either.

    An image-mode policy's backbone is constructed with ``pretrained=False`` and filled from the
    checkpoint, so this never reaches the network and never silently substitutes ImageNet weights
    for fine-tuned ones (``strict=True`` would fail instead).
    """
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    obs_mode = "image" if ckpt["model_args"].get("image_encoder") else "latent"
    if expect_obs_mode is not None and obs_mode != expect_obs_mode:
        raise ValueError(
            f"{checkpoint} is an {obs_mode}-observation policy but this pipeline requires "
            f"{expect_obs_mode!r} observations. Image-observation policies consume raw camera "
            f"frames, so they cannot be driven by the DC-AE latent world model."
        )
    model = GoalConditionedDiffusionPolicy(**ckpt["model_args"]).to(device).eval()
    model.load_state_dict(ckpt.get("ema") or ckpt["model"])
    extra = f", {ckpt['model_args']['image_encoder']['name']} backbone" if obs_mode == "image" else ""
    print(f"[eval] loaded {obs_mode}-observation policy ({'EMA' if ckpt.get('ema') else 'raw'} "
          f"weights{extra}) from {checkpoint}", flush=True)
    return model
