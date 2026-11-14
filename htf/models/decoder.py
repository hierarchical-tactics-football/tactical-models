"""Shared decoder: an MLP per agent that outputs its 20 future displacements in metres."""

from __future__ import annotations

import torch
from torch import nn

from htf.data import T_PRED


class Decoder(nn.Module):
    def __init__(self, d_in: int = 128, d_hidden: int = 128, t_pred: int = T_PRED):
        super().__init__()
        self.t_pred = t_pred
        self.mlp = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(),
                                 nn.Linear(d_hidden, d_hidden), nn.GELU(),
                                 nn.Linear(d_hidden, t_pred * 2))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z (B, N, d_in) -> per-step displacements (B, t_pred, N, 2)."""
        B, N, _ = z.shape
        return self.mlp(z).view(B, N, self.t_pred, 2).transpose(1, 2)
