"""Masked forecast errors in metres.

    meter = ErrorMeter()
    for batch in loader:
        pred = model(batch)                                   # (B, 20, 23, 2) metres
        meter.update(pred, batch)
    print(format_table(meter.compute()))

ADE@h is the mean error over steps 1..5h; FDE@h is the error at step 5h (5 Hz, so h s = 5h steps).
Errors are pooled over valid (agent, step) pairs, using `mask_fut`. Players and the ball are kept
apart, and each is split into all / transition / settled windows.
"""

from __future__ import annotations

import torch

HZ = 5
HORIZONS_S = (1, 2, 3, 4)
BALL_TYPE = 2  # agent_type value for the ball
GROUPS = [(a, p) for a in ("player", "ball") for p in ("all", "transition", "settled")]


def point_errors(pred: torch.Tensor, y_fut: torch.Tensor) -> torch.Tensor:
    """Euclidean error per (batch, step, agent): (B, T, N, 2) x 2 -> (B, T, N)."""
    return torch.linalg.norm(pred - y_fut, dim=-1)


def masked_ade_loss(pred: torch.Tensor, y_fut: torch.Tensor, mask_fut: torch.Tensor) -> torch.Tensor:
    """Mean error in metres over valid (agent, step) pairs; the training loss."""
    m = mask_fut.to(pred.dtype)
    return (point_errors(pred, y_fut) * m).sum() / m.sum().clamp_min(1)


class ErrorMeter:
    """Accumulates per-step error sums and counts per group, across batches."""

    def __init__(self, t_pred: int = 20):
        self.sum = {g: torch.zeros(t_pred, dtype=torch.float64) for g in GROUPS}
        self.count = {g: torch.zeros(t_pred, dtype=torch.float64) for g in GROUPS}

    @torch.no_grad()
    def update(self, pred: torch.Tensor, batch: dict) -> None:
        err = point_errors(pred.float(), batch["y_fut"].to(pred.device)).cpu().double()  # (B,T,N)
        mask = batch["mask_fut"].cpu()                                                    # (B,T,N)
        is_ball = (batch["agent_type"].cpu() == BALL_TYPE)[:, None, :]                    # (B,1,N)
        trans = batch["is_transition"].cpu()[:, None, None]                               # (B,1,1)
        agent_masks = {"player": ~is_ball, "ball": is_ball}
        phase_masks = {"all": torch.ones_like(trans), "transition": trans, "settled": ~trans}
        for a, p in GROUPS:
            m = (mask & agent_masks[a] & phase_masks[p]).double()
            self.sum[(a, p)] += (err * m).sum(dim=(0, 2))
            self.count[(a, p)] += m.sum(dim=(0, 2))

    def compute(self) -> dict:
        """{(agent, phase): {"ADE@1s": ..., "FDE@1s": ..., ...}} in metres (nan if no data)."""
        out = {}
        for g in GROUPS:
            s, c = self.sum[g], self.count[g]
            row = {}
            for h in HORIZONS_S:
                k = h * HZ
                row[f"ADE@{h}s"] = (s[:k].sum() / c[:k].sum()).item() if c[:k].sum() > 0 else float("nan")
                row[f"FDE@{h}s"] = (s[k - 1] / c[k - 1]).item() if c[k - 1] > 0 else float("nan")
            out[g] = row
        return out


def format_table(results: dict) -> str:
    cols = [f"{m}@{h}s" for m in ("ADE", "FDE") for h in HORIZONS_S]
    lines = [f"{'group':<20}" + "".join(f"{c:>9}" for c in cols)]
    for (a, p), row in results.items():
        lines.append(f"{a + '/' + p:<20}" + "".join(f"{row[c]:>9.2f}" for c in cols))
    return "\n".join(lines)
