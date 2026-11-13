"""Non-learned reference forecasts."""

from __future__ import annotations

import torch


def constant_velocity(batch: dict, lag: int = 2) -> torch.Tensor:
    """B2: extrapolate the velocity over the last `lag` steps (0.4 s at 5 Hz). Returns (B,20,N,2) metres.

    Agents not tracked at both steps get zero velocity (they stay at `last_pos`).
    """
    pos, mask = batch["obs_pos"], batch["mask_obs"]
    v = (pos[:, -1] - pos[:, -1 - lag]) / lag                                # (B,N,2) per step
    v = v * (mask[:, -1] & mask[:, -1 - lag]).unsqueeze(-1).to(v.dtype)
    t_pred = batch["y_fut"].shape[1]
    steps = torch.arange(1, t_pred + 1, dtype=v.dtype).view(1, -1, 1, 1)
    return batch["last_pos"].unsqueeze(1) + steps * v.unsqueeze(1)
