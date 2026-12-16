from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn

try:
    from diffusers import AutoencoderDC
except ImportError as exc:  # pragma: no cover - import error handled in init
    AutoencoderDC = None
    _DIFFUSERS_IMPORT_ERROR = exc
else:
    _DIFFUSERS_IMPORT_ERROR = None

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DCAE(nn.Module):
    """Wraps diffusers' AutoencoderDC to fit train.py's AE interface.

    train.py feeds ImageNet-normalized ("ViT space") images and expects the
    model to return ``(recon, latent)`` in that same space. DC-AE operates on
    ``[-1, 1]`` images, so this wrapper converts on the way in and out.

    Input:
        current_img: [B, 3, H, W] in ImageNet-normalized space

    Output:
        recon_img: [B, 3, H, W] in ImageNet-normalized space
        latent: [B, 32, H/32, W/32]
    """

    def __init__(
        self,
        dc_ae_model: str = "mit-han-lab/dc-ae-f32c32-mix-1.0-diffusers",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if AutoencoderDC is None:
            raise ImportError(
                "diffusers is required for DCAE. Install with `pip install diffusers`."
            ) from _DIFFUSERS_IMPORT_ERROR

        if pretrained:
            self.dc_ae = AutoencoderDC.from_pretrained(
                dc_ae_model, torch_dtype=torch.float32
            )
        else:
            cfg = AutoencoderDC.load_config(dc_ae_model)
            self.dc_ae = AutoencoderDC.from_config(cfg)

        self.register_buffer(
            "mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, current_img: Tensor) -> Tuple[Tensor, Tensor]:
        # ViT space -> [0, 1] -> [-1, 1]
        x = (current_img * self.std + self.mean) * 2.0 - 1.0
        latent = self.dc_ae.encode(x).latent
        y = self.dc_ae.decode(latent).sample
        # [-1, 1] -> [0, 1] -> ViT space
        recon = ((y * 0.5 + 0.5) - self.mean) / self.std
        return recon, latent
