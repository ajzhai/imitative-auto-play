from __future__ import annotations

import torch
from torch import Tensor, nn


class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class AdaLNBlock(nn.Module):
    """Self-attention + FFN block with AdaLN-zero conditioning (DiT-style).

    Adapted from ``AdaLNCausalBlock`` in the old codebase, with two differences:
      - the attention mask is supplied by the caller (a block-causal-by-timestep
        mask over the flattened ``(T, V, P)`` token sequence) rather than built
        as a token-level upper-triangular mask here;
      - ``cond`` is **per-timestep** ``(B, T, cond_dim)``. The AdaLN projection is
        computed on the ``T`` timesteps only, then broadcast across the tokens of
        each timestep. Since the flattened layout groups a timestep's tokens
        contiguously, this is exactly equivalent to a per-token projection but
        avoids redundant compute over the ``V * P`` identical conditions.
    """

    def __init__(self, dim: int, cond_dim: int, heads: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True,
        )
        self.mlp = FeedForward(dim=dim, mlp_dim=mlp_dim, dropout=dropout)
        # Zero-init so each block starts as the identity (modulo norm).
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim, bias=True))
        nn.init.constant_(self.adaLN[-1].weight, 0)
        nn.init.constant_(self.adaLN[-1].bias, 0)

    def forward(self, x: Tensor, cond: Tensor, attn_mask: Tensor) -> Tensor:
        seq_len, n_steps = x.shape[1], cond.shape[1]
        if seq_len % n_steps != 0:
            raise ValueError(
                f"sequence length {seq_len} not divisible by timesteps {n_steps}"
            )
        tokens_per_step = seq_len // n_steps
        # Project on the T timesteps, then expand to one modulation per token.
        mod = self.adaLN(cond).repeat_interleave(tokens_per_step, dim=1)  # (B, S, 6*dim)
        shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)

        x_n = self.norm1(x) * (1 + scale1) + shift1
        attn_out, _ = self.attn(x_n, x_n, x_n, attn_mask=attn_mask, need_weights=False)
        x = x + gate1 * attn_out

        x_n = self.norm2(x) * (1 + scale2) + shift2
        x = x + gate2 * self.mlp(x_n)
        return x


class CausalAdaLNPredictor(nn.Module):
    """Stack of AdaLN-zero blocks with a caller-supplied causal mask.

    Positional / temporal / view information is injected by the world model
    (per-timestep per-view learnable embeddings) before this module runs, so the
    predictor itself adds no positional embedding.

    Input:  ``x (B, S, dim)``, ``cond (B, T, cond_dim)`` (per-timestep, with
            ``S`` divisible by ``T``), ``attn_mask (S, S)`` bool (``True`` =
            disallowed).
    Output: ``(B, S, dim)``.
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError("depth must be > 0")
        self.layers = nn.ModuleList(
            [
                AdaLNBlock(dim=dim, cond_dim=cond_dim, heads=heads, mlp_dim=mlp_dim, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, cond: Tensor, attn_mask: Tensor) -> Tensor:
        for block in self.layers:
            x = block(x, cond, attn_mask)
        return self.norm(x)
