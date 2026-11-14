"""Interchangeable cores between the shared encoder and decoder.

The interface every core follows (frozen; see CLAUDE.md, "Architecture contract"):

    core = SomeCore(d)                 # d = encoder width
    z = core(x_tilde, batch)           # x_tilde (B, N, d) -> z (B, N, core.d_out)

- `batch` is the loader's dict. A core may read `context`, `last_event`, `team`, `agent_type`
  and `mask_obs` from it, but nothing from inside the encoder.
- `core.d_out` tells the decoder its input width.
- A core must stay equivariant to agent order and must not mix information into agents that
  were never tracked (`~batch["mask_obs"].any(1)`).
"""

from __future__ import annotations

import torch
from torch import nn


class Core(nn.Module):
    """Base class: subclasses set `d_out` and implement `forward(x_tilde, batch)`."""

    d_out: int

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> torch.Tensor:
        raise NotImplementedError


class IdentityCore(Core):
    """No reasoning core: the decoder reads the encoder output directly (baseline B3)."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.d_out = d

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> torch.Tensor:
        return x_tilde
