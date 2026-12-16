from __future__ import annotations

from einops import rearrange
from torch import Tensor, nn


class LatentPatchEmbed(nn.Module):
    """Patch-embed a DC-AE latent ``(C, h, w)`` into spatial tokens.

    A ``Conv2d`` with ``kernel_size = stride = patch`` maps the latent channel
    dim ``C`` to ``emb_dim`` and (optionally) downsamples the spatial grid.
    With ``patch=1`` the grid is preserved, giving ``P = h * w`` tokens.

    Input:  ``(N, C, h, w)``
    Output: ``(N, P, emb_dim)`` where ``P = (h // patch) * (w // patch)``.
    """

    def __init__(self, in_channels: int, emb_dim: int, patch: int = 1) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, emb_dim, kernel_size=patch, stride=patch)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)
        return rearrange(x, "n d h w -> n (h w) d")


class TemporalEncoder(nn.Module):
    """Per-timestep embedding for proprio / action streams.

    A ``Conv1d`` with ``kernel_size=1`` (mirrors ``ProprioceptiveEmbedding`` from
    the old codebase but never mixes across time, so it cannot leak future
    information into past timesteps).

    Input:  ``(B, T, in_chans)``
    Output: ``(B, T, emb_dim)``
    """

    def __init__(self, in_chans: int, emb_dim: int) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=1, stride=1)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 1)  # (B, in_chans, T)
        x = self.patch_embed(x)  # (B, emb_dim, T)
        return x.permute(0, 2, 1)  # (B, T, emb_dim)
