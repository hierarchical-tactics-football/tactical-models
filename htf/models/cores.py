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


class LSTMCell(nn.Module):
    """Standard LSTM cell written out by hand (same equations as `nn.LSTMCell`).

    Hand-written because `nn.GRUCell` returned NaN on the MPS backend (see plan.md); this keeps
    the baseline safe from the same class of bug.
    """

    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.x = nn.Linear(d_in, 4 * d)
        self.h = nn.Linear(d, 4 * d, bias=False)

    def forward(self, x, state):
        h, c = state
        i, f, g, o = (self.x(x) + self.h(h)).chunk(4, dim=-1)
        c = torch.sigmoid(f + 1.0) * c + torch.sigmoid(i) * torch.tanh(g)   # +1: forget gate starts open
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class LSTMCore(Core):
    """LSTM baseline: a 2-layer LSTM run independently per agent for `t_pred` steps.

    The input at every step is the agent's encoder vector x̃ plus a learned step embedding (step
    index, not agent identity), so the LSTM can unroll a different state per forecast step. Its
    final top-layer hidden state is the per-agent output z that the shared decoder reads. It sees
    only its own agent's x̃: no message passing, no context, no team states.

    Agents that were never tracked in the window get z = 0.
    """

    def __init__(self, d: int = 128, n_layers: int = 2, t_pred: int = 20):
        super().__init__()
        self.d_out, self.d, self.t_pred = d, d, t_pred
        self.step_emb = nn.Parameter(torch.zeros(t_pred, d))
        nn.init.normal_(self.step_emb, std=0.02)
        self.cells = nn.ModuleList(LSTMCell(d, d) for _ in range(n_layers))

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> torch.Tensor:
        B, N, d = x_tilde.shape
        flat = x_tilde.reshape(B * N, d)
        states = [(flat.new_zeros(B * N, d), flat.new_zeros(B * N, d)) for _ in self.cells]
        for t in range(self.t_pred):
            inp = flat + self.step_emb[t]
            for k, cell in enumerate(self.cells):
                states[k] = cell(inp, states[k])
                inp = states[k][0]
        seen = batch["mask_obs"].any(dim=1).unsqueeze(-1).to(x_tilde.dtype)       # (B,N,1)
        return inp.view(B, N, d) * seen
