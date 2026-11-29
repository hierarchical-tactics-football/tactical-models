"""Kinematic inputs and the damped-velocity anchor (model `kin`).

Both use observed positions only. They don't read the velocity channel, whose last observed step
looks 40 ms into the forecast (findings.md, 2026-11-29).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from htf.data import NODE_FEATURES, T_PRED

N_KIN = 4
N_NODE_KIN = len(NODE_FEATURES) + N_KIN
OFFSET_SCALE, STEP_SCALE = 10.0, 2.0    # metres; both features end up roughly unit range


def kin_features(batch: dict) -> torch.Tensor:
    """(B,T,N,4): offset from the agent's own last position, and displacement since the last step."""
    pos, mask = batch["obs_pos"], batch["mask_obs"]
    offset = (pos - batch["last_pos"].unsqueeze(1)) / OFFSET_SCALE
    offset = offset * (mask & mask[:, -1:]).unsqueeze(-1).to(pos.dtype)
    step = torch.zeros_like(pos)
    step[:, 1:] = (pos[:, 1:] - pos[:, :-1]) / STEP_SCALE * (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1).to(pos.dtype)
    return torch.cat([offset, step], dim=-1)


class KinEncoder(nn.Module):
    """Feeds an encoder `x_obs` plus `kin_features`. Cores still get the original batch."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, batch: dict) -> torch.Tensor:
        return self.encoder({**batch, "x_obs": torch.cat([batch["x_obs"], kin_features(batch)], dim=-1)})


class DampedVelocity(nn.Module):
    """Displacement v tau (1 - exp(-t / tau)) at each forecast step, tau learned per agent type.

    v is the velocity over the last 0.4 s, as in B2, and zero if the agent wasn't tracked at both
    ends. Initial tau: 4 s for players, 1.5 s for the ball (near the best values on train windows).
    """

    def __init__(self, t_pred: int = T_PRED, dt: float = 0.2, lag: int = 2):
        super().__init__()
        self.lag, self.dt = lag, dt
        self.log_tau = nn.Parameter(torch.tensor([math.log(4.0), math.log(4.0), math.log(1.5)]))
        self.register_buffer("t", torch.arange(1, t_pred + 1).float() * dt, persistent=False)

    def forward(self, batch: dict) -> torch.Tensor:
        pos, mask = batch["obs_pos"], batch["mask_obs"]
        v = (pos[:, -1] - pos[:, -1 - self.lag]) / (self.lag * self.dt)                    # (B,N,2) m/s
        v = v * (mask[:, -1] & mask[:, -1 - self.lag]).unsqueeze(-1).to(v.dtype)
        tau = self.log_tau.exp()[batch["agent_type"]].unsqueeze(1)                         # (B,1,N)
        h = tau * (1 - torch.exp(-self.t.view(1, -1, 1) / tau))                            # (B,T,N) seconds
        return h.unsqueeze(-1) * v.unsqueeze(1)                                            # (B,T,N,2) metres
