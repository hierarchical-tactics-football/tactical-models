"""HRM that refines its own forecast (model `refine`).

In `HRMCore` every segment gets the same input, and its state stops changing within the first
segment (findings.md, 2026-11-21). Here segment m also reads segment m-1's forecast: an embedding
of each agent's predicted displacements, and an attention bias from the edge features at the
predicted positions 2 s ahead. It then outputs a correction to that forecast. Everything passed
between segments is detached, as in HRM.

This couples the core to the decoder, which the architecture contract otherwise keeps apart, so
it is a whole forecaster rather than a `Core`.
"""

from __future__ import annotations

import torch
from torch import nn

from htf.data import edge_features
from htf.models.cores import HRMCore
from htf.models.decoder import Decoder

FEEDBACK_STEPS = (4, 9, 14, 19)     # forecast at 1, 2, 3, 4 s
EDGE_STEP = 9                       # edges at 2 s


class RefineHRM(nn.Module):
    def __init__(self, encoder: nn.Module, d: int = 128, heads: int = 4, history: bool = True):
        super().__init__()
        self.encoder = encoder
        self.core = HRMCore(d, heads=heads, history=history)       # its modules; the loop is below
        self.decoder = Decoder(d_in=d, d_hidden=d)
        self.feedback = nn.Sequential(nn.Linear(2 * len(FEEDBACK_STEPS), d, bias=False), nn.SiLU(),
                                      nn.Linear(d, d, bias=False))  # no bias: zero for segment 1
        self.future_bias = nn.Linear(4, heads, bias=False)

    def forward_all(self, batch: dict) -> list:
        core, x = self.core, self.encoder(batch)
        B, N, d = x.shape
        seen = batch["mask_obs"].any(dim=1)
        seen_f = seen.unsqueeze(-1).to(x.dtype)
        slot = nn.functional.one_hot(batch["agent_type"], 3).to(x.dtype)
        last = batch["last_pos"].unsqueeze(1)
        e = edge_features(batch["obs_pos"][:, -1], batch["team"], batch["mask_obs"][:, -1]) / core.edge_scale
        now_bias = core.edge_bias(e)
        c = core.context_mlp(torch.cat([batch["context"], core.event_emb(batch["last_event"]),
                                        core.event_by_emb(batch["last_event_by"])], dim=-1)).unsqueeze(1)
        hist, valid = core._slot_history(batch, slot) if core.history else (None, None)

        z_L, z_H = core.z_L0.expand(B, N, d), core.z_H0.expand(B, 3, d)
        disp = x.new_zeros(B, 20, N, 2)                                  # forecast so far, minus last_pos
        outputs = []
        for _ in range(core.n_segments):
            fb = self.feedback(disp[:, FEEDBACK_STEPS].permute(0, 2, 1, 3).reshape(B, N, -1) / 10.0) * seen_f
            e = edge_features(batch["last_pos"] + disp[:, EDGE_STEP], batch["team"], seen) / core.edge_scale
            bias = (now_bias + self.future_bias(e)).permute(0, 3, 1, 2)
            for i in range(1, core.n_cycles * core.t_steps + 1):
                z_L = core.f_L(z_L + torch.matmul(slot, z_H) + x + fb, key_mask=seen, attn_bias=bias)
                if i % core.t_steps == 0:
                    read = core._read_history(z_H, hist, valid) if core.history else 0
                    z_H = core.f_H(z_H + core._pool(z_L, slot, seen) + c + read)
            z = (z_L + torch.matmul(slot, z_H)) * seen_f
            new = disp + self.decoder(z).cumsum(dim=1)
            outputs.append(last + new)
            disp, z_L, z_H = new.detach(), z_L.detach(), z_H.detach()
        return outputs

    def forward(self, batch: dict) -> torch.Tensor:
        return self.forward_all(batch)[-1]
