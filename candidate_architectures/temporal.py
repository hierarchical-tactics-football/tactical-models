"""Temporal cores: the core steps through time, so HRM's fast and slow modules get real timescales.

The HRM analysis (analysis/plan.md, findings.md 2026-12-08) found that `HRMCore` iterates on one
static summary of the 4 s, so one cycle matches the whole loop and the "slow" state changes as fast
as the fast one. Here the core itself runs over time:

    observed frames t = 1..20 (0.2 s each)      future steps k = 1..20
    frame -> per-frame graph encoder -> h_t      predicted frame -> same encoder -> h_k
    low level:  every frame  (0.2 s)             predicts the step's displacement, then updates
    high level: every `period` frames (1 s)      keeps updating every second in the forecast too

Models (registered in `registry.py`, trained with `train.py` like the other candidates):
- `thrm`: TemporalHRM, high level every 5 frames.
- `thrm_flat`: the same, high level every frame. Ablation A1 in spirit: is it the *separation*
  of timescales that helps, rather than the extra module?
- `tlstm`: TemporalLSTM, the same pipeline with a per-agent LSTM instead of the HRM modules
  (interaction only through the per-frame graph encoder, like the existing LSTM baseline).

Both decode autoregressively: each predicted frame is embedded with the observed frames' encoder,
with edges rebuilt from the predicted positions. Predicted positions are detached where they become
the next input, so gradients flow through the recurrent states, not back through earlier outputs.

Version 2 (`thrm2`, `thrm2_flat`, `tlstm2`), after the analysis of `thrm` (findings.md,
2026-12-08): `thrm`'s high level became slower than its low level, as intended, but its forecasts
were worst at short range (0.35 m at 1 s, against about 0.25 m for B3) and its low-level attention
was uniform by distance. So:
- `anchor=True`: each step's displacement = the damped-velocity step (as `kin`, learned decay time
  per agent type) + a learned correction, starting at zero. The model no longer has to rebuild each
  agent's motion from its state.
- `local=True` (HRM only): the low-level attention gets a learned distance penalty per head,
  -softplus(w) * distance / 10 m, starting at 0.55 per 10 m, so it starts local and can widen.
"""

from __future__ import annotations

import json

import torch
from torch import nn

from htf.data import DATA_ROOT, T_OBS, T_PRED, edge_features
from htf.models.cores import HRMCore, LSTMCell
from htf.models.encoder import GraphEncoder

from .inputs import DampedVelocity

_META = json.loads((DATA_ROOT / "meta.json").read_text())
POS_SCALE = torch.tensor(_META["position_scale_m"])            # (52.5, 34) metres
VEL_SCALE = float(_META["velocity_scale_mps"])                 # 10 m/s
DT = 0.2
BALL_TYPE = 2


class FrameEncoder(GraphEncoder):
    """`GraphEncoder` without its GRU: node embedding + graph attention, one graph per frame."""

    def __init__(self, **kw):
        super().__init__(**kw)
        del self.gru                       # time is the core's job here

    def embed(self, x, pos, mask, batch):
        """x (B,T,N,F) node features, pos (B,T,N,2) metres, mask (B,T,N) -> (B,T,N,d), zero where masked."""
        B, T, N, _ = x.shape
        emb = torch.cat([self.type_emb(batch["agent_type"]), self.role_emb(batch["role"])], dim=-1)
        h = self.node_in(torch.cat([x, emb.unsqueeze(1).expand(B, T, N, -1)], dim=-1))
        h, m = h.flatten(0, 1), mask.flatten(0, 1)
        team = batch["team"].unsqueeze(1).expand(B, T, N).flatten(0, 1)
        e = edge_features(pos.flatten(0, 1), team, m) / self.edge_scale
        h = h * m.unsqueeze(-1).to(h.dtype)
        for layer in self.layers:
            h = layer(h, e, m)
        return h.view(B, T, N, self.d)

    def frames(self, batch):
        return self.embed(batch["x_obs"], batch["obs_pos"], batch["mask_obs"], batch)


def predicted_frame(pos, step, batch, seen):
    """Node features (B,1,N,9) of a predicted frame, built like the loader's: position, velocity and
    offset to the ball (normalised), then the last observed load features (they change slowly)."""
    scale = POS_SCALE.to(pos.device)
    is_ball = (batch["agent_type"] == BALL_TYPE).to(pos.dtype)                       # (B,N)
    ball = torch.matmul(is_ball.unsqueeze(1), pos)                                    # (B,1,2)
    x = torch.cat([pos / scale, step / DT / VEL_SCALE, (pos - ball) / scale, batch["x_obs"][:, -1, :, 6:]], dim=-1)
    return (x * seen.unsqueeze(-1).to(x.dtype)).unsqueeze(1)


class StepHead(nn.Module):
    """State (B,N,d) -> displacement for the next 0.2 s (B,N,2), metres; starts at zero."""

    def __init__(self, d):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z):
        return self.mlp(z)


class _Rollout(nn.Module):
    """Shared loop: observe 20 frames, then predict 20 steps. Subclasses define `init_state`,
    `step(state, h, mask, pos, t)` and `readout(state)`."""

    def __init__(self, d: int = 128, anchor: bool = False):
        super().__init__()
        self.d = d
        self.encoder = FrameEncoder(d=d)
        self.head = StepHead(d)
        self.anchor = DampedVelocity() if anchor else None

    def forward_all(self, batch: dict, record: dict | None = None) -> list:
        frames = self.encoder.frames(batch)                                          # (B,T,N,d)
        mask = batch["mask_obs"]
        seen = mask.any(dim=1)
        state = self.init_state(batch)
        for t in range(frames.shape[1]):
            state = self.step(state, frames[:, t], mask[:, t], batch["obs_pos"][:, t], t, batch, record)
        if record is not None:                                                      # states "now"
            record["x"] = frames[:, -1]
            record["z_L_now"] = self.readout_low(state)
            record["z_H_now"] = state.get("z_H") if isinstance(state, dict) else None
        pos = batch["last_pos"]
        out = []
        steps = None
        if self.anchor is not None:                                                  # damped-velocity steps
            cum = self.anchor(batch)                                                 # (B,20,N,2)
            steps = cum - torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], dim=1)
        for k in range(T_PRED):
            delta = self.head(self.readout(state))
            if steps is not None:
                delta = delta + steps[:, k]
            delta = delta * seen.unsqueeze(-1).to(pos.dtype)
            pos = pos + delta
            out.append(pos)
            if k + 1 < T_PRED:
                x = predicted_frame(pos.detach(), delta.detach(), batch, seen)
                h = self.encoder.embed(x, pos.detach().unsqueeze(1), seen.unsqueeze(1), batch)[:, 0]
                state = self.step(state, h, seen, pos.detach(), frames.shape[1] + k, batch, record)
        return [torch.stack(out, dim=1)]                                             # (B,20,N,2)

    def forward(self, batch: dict) -> torch.Tensor:
        return self.forward_all(batch)[-1]


class TemporalHRM(_Rollout):
    """HRM modules stepping through time: low level every frame, high level every `period` frames.

    Uses `HRMCore`'s blocks (f_L, f_H, pooling, context, edge bias, initial states) with the same
    update rules; only the schedule and inputs differ. `knockout` (set by the analysis) switches parts
    off at test time, as `analysis/hrm_trace.py` does for `HRMCore`.
    """

    def __init__(self, d: int = 128, heads: int = 4, period: int = 5, anchor: bool = False, local: bool = False):
        super().__init__(d, anchor)
        self.period = period
        # softplus(-0.3) = 0.55 -> a penalty of 0.55 per 10 m at the start
        self.dist_weight = nn.Parameter(torch.full((heads,), -0.3)) if local else None
        self.core = HRMCore(d, heads=heads)
        self.knockout = None             # (analysis.hrm_trace.Knockout, permutation of the batch) or None

    def init_state(self, batch):
        B, N = batch["agent_type"].shape
        c = self.core
        ctx = c.context_mlp(torch.cat([batch["context"], c.event_emb(batch["last_event"]),
                                       c.event_by_emb(batch["last_event_by"])], dim=-1)).unsqueeze(1)
        slot = nn.functional.one_hot(batch["agent_type"], 3).to(ctx.dtype)
        return {"z_L": c.z_L0.expand(B, N, self.d), "z_H": c.z_H0.expand(B, 3, self.d), "ctx": ctx, "slot": slot}

    def _ko(self):
        return self.knockout[0] if self.knockout is not None else None

    def _high(self, z_H):
        ko = self._ko()
        if ko is None or ko.high == "normal":
            return z_H
        return torch.zeros_like(z_H) if ko.high == "zero" else z_H[self.knockout[1]]

    def step(self, state, h, mask, pos, t, batch, record):
        c, ko = self.core, self._ko()
        e = edge_features(pos, batch["team"], mask) / c.edge_scale
        bias = c.edge_bias(e).permute(0, 3, 1, 2)                                     # (B,H,N,N)
        if self.dist_weight is not None:
            dist = torch.cdist(pos, pos) / 10.0                                       # (B,N,N), per 10 m
            bias = bias - nn.functional.softplus(self.dist_weight).view(1, -1, 1, 1) * dist.unsqueeze(1)
        if ko is not None and not ko.edge_bias:
            bias = torch.zeros_like(bias)
        if ko is not None and not ko.interaction:
            N = mask.shape[1]
            eye = torch.eye(N, dtype=torch.bool, device=bias.device)
            bias = bias + torch.zeros(N, N, device=bias.device).masked_fill(~eye, -1e9)
        z_L, z_H, slot = state["z_L"], state["z_H"], state["slot"]
        inp = z_L + torch.matmul(slot, self._high(z_H)) + h
        new = c.f_L(inp, key_mask=mask, attn_bias=bias)
        z_L = torch.where(mask.unsqueeze(-1), new, z_L)                               # untracked: keep state
        if record is not None:
            record.setdefault("z_L", []).append(z_L)
            if t == T_OBS - 1:                                                        # last observed frame
                from analysis.hrm_trace import attention
                record["attn"] = attention(c.f_L, inp, mask, bias)
        if (t + 1) % self.period == 0:
            pool = c._pool(z_L, slot, mask) if ko is None or ko.pool else 0
            ctx = state["ctx"] if ko is None or ko.context else 0
            z_H = c.f_H(z_H + pool + ctx)
            if record is not None:
                record.setdefault("z_H", []).append(z_H)
        return {**state, "z_L": z_L, "z_H": z_H}

    def readout(self, state):
        return state["z_L"] + torch.matmul(state["slot"], self._high(state["z_H"]))

    def readout_low(self, state):
        return state["z_L"]


class TemporalLSTM(_Rollout):
    """A 2-layer per-agent LSTM stepping through the same frames (no core-level interaction)."""

    def __init__(self, d: int = 128, n_layers: int = 2, anchor: bool = False):
        super().__init__(d, anchor)
        self.cells = nn.ModuleList(LSTMCell(d, d) for _ in range(n_layers))

    def init_state(self, batch):
        B, N = batch["agent_type"].shape
        z = batch["last_pos"].new_zeros(B * N, self.d)
        return {"cells": [(z, z) for _ in self.cells], "shape": (B, N)}

    def step(self, state, h, mask, pos, t, batch, record):
        B, N, d = h.shape
        keep = mask.reshape(B * N, 1)
        inp, cells = h.reshape(B * N, d), []
        for cell, (hc, cc) in zip(self.cells, state["cells"]):
            h2, c2 = cell(inp, (hc, cc))
            h2, c2 = torch.where(keep, h2, hc), torch.where(keep, c2, cc)
            cells.append((h2, c2))
            inp = h2
        if record is not None:
            record.setdefault("z_L", []).append(inp.view(B, N, d))
        return {**state, "cells": cells}

    def readout(self, state):
        B, N = state["shape"]
        return state["cells"][-1][0].view(B, N, self.d)

    readout_low = readout
