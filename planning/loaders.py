"""World-model loading for planning (from the original ``planning/loaders.py``)."""

from __future__ import annotations

import torch

from world_model.generative_world_model import GenerativeWorldModel


def load_wm(checkpoint: str, device: torch.device, dyn_infer_steps=None) -> GenerativeWorldModel:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    wm = GenerativeWorldModel(**ckpt["model_args"]).to(device).eval()
    wm.load_state_dict(ckpt.get("ema") or ckpt["model"])
    if dyn_infer_steps is not None:
        wm.dyn_infer_steps = int(dyn_infer_steps)
    # Frameskip is a data-prep concept (not stored on the model): recover it from the training
    # config so the planner chunks actions / spaces context frames correctly (see CEMPlanner).
    wm.frameskip = int(ckpt.get("config", {}).get("data", {}).get("frameskip", 1))
    print(f"[eval] loaded WM ({'EMA' if ckpt.get('ema') else 'raw'}) from {checkpoint} | "
          f"num_hist={wm.num_hist} frameskip={wm.frameskip} dyn_infer_steps={wm.dyn_infer_steps}", flush=True)
    return wm


def load_reward(checkpoint: str, device: torch.device):
    """Learned reward models are not used in the paper and are not part of this release."""
    raise NotImplementedError(
        f"reward_checkpoint={checkpoint!r}: learned reward models are not included in this release; "
        f"set reward_checkpoint: null.")
