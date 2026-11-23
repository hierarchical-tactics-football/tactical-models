"""LSTM core and decoder with extra size knobs (architecture search only).

Temporary copies of `htf.models.cores.LSTMCore` and `htf.models.decoder.Decoder`; with default
arguments each computes exactly what the original computes, with the same parameter names.

- `ResizedLSTMCore(d, hidden, n_layers)`: LSTM width `hidden` (original: hidden = d). When
  hidden != d, `out` maps the final hidden state back to width d, so `d_out` stays d. This is
  the fairness control: the LSTM gets a size search with the same budget as HRM's.
- `DeepDecoder(d_in, d_hidden, depth)`: `depth` hidden layers (original: 2).
"""

from __future__ import annotations

import torch
from torch import nn

from htf.data import T_PRED
from htf.models.cores import Core, LSTMCell


class ResizedLSTMCore(Core):
    def __init__(self, d: int = 128, hidden: int | None = None, n_layers: int = 2, t_pred: int = 20):
        super().__init__()
        hidden = hidden or d
        self.d_out, self.d, self.hidden, self.t_pred = d, d, hidden, t_pred
        self.step_emb = nn.Parameter(torch.zeros(t_pred, d))
        nn.init.normal_(self.step_emb, std=0.02)
        self.cells = nn.ModuleList(LSTMCell(d if k == 0 else hidden, hidden) for k in range(n_layers))
        self.out = nn.Identity() if hidden == d else nn.Linear(hidden, d)

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> torch.Tensor:
        B, N, d = x_tilde.shape
        flat = x_tilde.reshape(B * N, d)
        states = [(flat.new_zeros(B * N, self.hidden), flat.new_zeros(B * N, self.hidden)) for _ in self.cells]
        for t in range(self.t_pred):
            inp = flat + self.step_emb[t]
            for k, cell in enumerate(self.cells):
                states[k] = cell(inp, states[k])
                inp = states[k][0]
        seen = batch["mask_obs"].any(dim=1).unsqueeze(-1).to(x_tilde.dtype)       # (B,N,1)
        return self.out(inp).view(B, N, d) * seen


class DeepDecoder(nn.Module):
    """MLP per agent -> 20 displacements in metres, with `depth` hidden layers."""

    def __init__(self, d_in: int = 128, d_hidden: int = 128, depth: int = 2, t_pred: int = T_PRED):
        super().__init__()
        self.t_pred = t_pred
        layers, width = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(width, d_hidden), nn.GELU()]
            width = d_hidden
        self.mlp = nn.Sequential(*layers, nn.Linear(width, t_pred * 2))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z (B, N, d_in) -> per-step displacements (B, t_pred, N, 2)."""
        B, N, _ = z.shape
        return self.mlp(z).view(B, N, self.t_pred, 2).transpose(1, 2)
