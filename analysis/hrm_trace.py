"""Run an HRM forecaster step by step: record its states, and switch parts of it off.

    model, kind = load_hrm("runs/hrmhist_s0_full")       # or a candidate `refine` run, or a NAS trial
    out = trace(model, batch)                            # same forecasts as model.forward_all(batch)
    out = trace(model, batch, Knockout(high="shuffle"))  # ... with the high-level state shuffled

Supported: `htf` Forecaster with `HRMCore` (any options) or `nas` `ResizedHRMCore`, the candidate
`RefineHRM`, and the candidate `TemporalHRM` (`thrm`, `thrm_flat`; it records its own states). The loop below mirrors `HRMCore.forward` and `RefineHRM.forward_all` line for
line; `tests/test_hrm_analysis.py` checks the traced forecasts equal the models' own.

Knockouts (all at test time, nothing retrained):
- high = "zero" | "shuffle": the high-level state z_H is replaced, wherever it is read (the low-level
  input and the output), by zeros or by z_H of another window in the batch.
- interaction = False: the low-level attention only sees each agent itself (no message passing in
  the core; the encoder still passes messages).
- edge_bias = False: the low-level attention ignores the edge features.
- pool / context / history = False: that input to the high-level update is dropped.
- steps: low-level steps per segment (default N_c x T); segments: number of segments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from htf.data import edge_features


@dataclass
class Knockout:
    high: str = "normal"          # normal | zero | shuffle
    interaction: bool = True
    edge_bias: bool = True
    pool: bool = True
    context: bool = True
    history: bool = True
    steps: int | None = None
    segments: int | None = None

    def label(self) -> str:
        parts = [f"high={self.high}"] if self.high != "normal" else []
        parts += [k for k in ("interaction", "edge_bias", "pool", "context", "history") if not getattr(self, k)]
        parts += [f"steps={self.steps}"] if self.steps else []
        parts += [f"segments={self.segments}"] if self.segments else []
        return ", ".join(("no " + p if "=" not in p else p) for p in parts) or "full model"


def load_hrm(run_dir, device: str = "cpu"):
    """(model in eval mode, kind) where kind is 'hrm' (htf or nas core) or 'refine'."""
    run_dir = Path(run_dir)
    if (run_dir / "best.pt").exists():
        from viz.models import load_run
        model, _ = load_run(run_dir, device)
    else:                                   # a nas trial folder: last.pt with its genome
        from nas.space import build
        ckpt = torch.load(run_dir / "last.pt", map_location=device)
        model = build(ckpt["genome"], ckpt["core"])
        model.load_state_dict(ckpt["model"])
        model = model.to(device).eval()
    if type(model).__name__ == "RefineHRM":
        return model, "refine"
    if type(model).__name__ == "TemporalHRM":
        return model, "temporal"
    if not hasattr(model, "core") or not hasattr(model.core, "f_H"):
        raise SystemExit(f"{run_dir} is not an HRM model")
    return model, "hrm"


def attention(block, x, key_mask=None, attn_bias=None):
    """(B, heads, N, N) attention probabilities of an HRM block's first attention layer."""
    if isinstance(block, nn.ModuleList):                 # ResizedHRMCore's BlockStack
        block = block[0]
    B, N, d = x.shape
    q, k, _ = block.qkv(x).view(B, N, 3, block.heads, block.dh).permute(2, 0, 3, 1, 4)
    s = torch.matmul(q, k.transpose(-1, -2)) / block.dh ** 0.5
    if attn_bias is not None:
        s = s + attn_bias
    if key_mask is not None:
        s = s.masked_fill(~key_mask[:, None, None, :], -1e9)
    return torch.softmax(s, dim=-1)


@torch.no_grad()
def trace(model, batch: dict, ko: Knockout | None = None, perm: torch.Tensor | None = None) -> dict:
    """Forecasts per segment, and the states after every update.

    Returns {"forecasts": [(B,20,N,2)] per segment, "z_L": [(B,N,d)] after every low-level step,
    "z_H": [(B,3,d_H)] after every high-level update, "x": encoder output (B,N,d), "seen": (B,N),
    "attn": low-level attention (B,heads,N,N) in the last step}.
    """
    ko = ko or Knockout()
    if type(model).__name__ == "TemporalHRM":
        return _trace_temporal(model, batch, ko, perm)
    refine = type(model).__name__ == "RefineHRM"
    core = model.core
    x = model.encoder(batch)
    B, N, d = x.shape
    seen = batch["mask_obs"].any(dim=1)
    seen_f = seen.unsqueeze(-1).to(x.dtype)
    slot = nn.functional.one_hot(batch["agent_type"], 3).to(x.dtype)
    to_L = getattr(core, "to_L", nn.Identity())
    last = batch["last_pos"].unsqueeze(1)
    e_now = edge_features(batch["obs_pos"][:, -1], batch["team"], batch["mask_obs"][:, -1]) / core.edge_scale
    now_bias = core.edge_bias(e_now)                                                    # (B,N,N,H)
    c = core.context_mlp(torch.cat([batch["context"], core.event_emb(batch["last_event"]),
                                    core.event_by_emb(batch["last_event_by"])], dim=-1)).unsqueeze(1)
    hist = valid = None
    if core.history:
        hist, valid = core._slot_history(batch, slot)
    if perm is None:
        perm = torch.roll(torch.arange(B, device=x.device), 1)       # another window, never itself
    self_only = None
    if not ko.interaction:
        eye = torch.eye(N, dtype=torch.bool, device=x.device)
        self_only = torch.zeros(N, N, device=x.device).masked_fill(~eye, -1e9)

    def high(z_H):
        if ko.high == "zero":
            return torch.zeros_like(z_H)
        return z_H[perm] if ko.high == "shuffle" else z_H

    z_L = core.z_L0.expand(B, N, d)
    z_H = core.z_H0.expand(B, 3, core.z_H0.shape[-1])
    n_steps = ko.steps or core.n_cycles * core.t_steps
    n_segments = ko.segments or core.n_segments_eval
    disp = x.new_zeros(B, 20, N, 2)
    out = {"forecasts": [], "z_L": [], "z_H": [], "x": x, "seen": seen, "attn": None}
    for _ in range(n_segments):
        fb = 0
        bias = now_bias
        if refine:
            from candidate_architectures.refine import EDGE_STEP, FEEDBACK_STEPS
            fb = model.feedback(disp[:, FEEDBACK_STEPS].permute(0, 2, 1, 3).reshape(B, N, -1) / 10.0) * seen_f
            e = edge_features(batch["last_pos"] + disp[:, EDGE_STEP], batch["team"], seen) / core.edge_scale
            bias = now_bias + model.future_bias(e)
        bias = bias.permute(0, 3, 1, 2) if ko.edge_bias else torch.zeros_like(bias.permute(0, 3, 1, 2))
        if self_only is not None:
            bias = bias + self_only
        for i in range(1, n_steps + 1):
            inp = z_L + torch.matmul(slot, to_L(high(z_H))) + x + fb
            if i == n_steps:
                out["attn"] = attention(core.f_L, inp, seen, bias)
            z_L = core.f_L(inp, key_mask=seen, attn_bias=bias)
            out["z_L"].append(z_L)
            if i % core.t_steps == 0:
                read = core._read_history(z_H, hist, valid) if core.history and ko.history else 0
                pool = core._pool(z_L, slot, seen) if ko.pool else 0
                z_H = core.f_H(z_H + pool + (c if ko.context else 0) + read)
                out["z_H"].append(z_H)
        z = (z_L + torch.matmul(slot, to_L(high(z_H)))) * seen_f
        if refine:
            disp = disp + model.decoder(z).cumsum(dim=1)
            out["forecasts"].append(last + disp)
        else:
            out["forecasts"].append(last + model.decoder(z).cumsum(dim=1))
    return out


def _trace_temporal(model, batch, ko, perm):
    """TemporalHRM records its own states; knockouts are applied through `model.knockout`.

    `z_L` / `z_H` list every update through observation and forecast (each step is 0.2 s of play);
    `z_L_now` / `z_H_now` are the states at the last observed frame, used for probes and slowness."""
    if ko.steps or ko.segments or not ko.history:
        raise ValueError("steps, segments and history knockouts don't apply to TemporalHRM")
    B = batch["x_obs"].shape[0]
    if perm is None:
        perm = torch.roll(torch.arange(B, device=batch["x_obs"].device), 1)
    record = {}
    model.knockout = None if ko == Knockout() else (ko, perm)
    try:
        forecasts = model.forward_all(batch, record)
    finally:
        model.knockout = None
    return {"forecasts": forecasts, "z_L": record["z_L"], "z_H": record["z_H"], "x": record["x"],
            "z_L_now": record["z_L_now"], "z_H_now": record["z_H_now"],
            "seen": batch["mask_obs"].any(dim=1), "attn": record["attn"]}
