"""Model names for `train.py --model`. `build("kin", core="hrm")` returns a trainable forecaster.

Every model has `forward_all(batch)` (list of forecasts, one per supervised segment) and
`forward(batch)` (the last one), so `htf.models.training_loss` and `htf.train.evaluate` work.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from htf.models import CORES, build_model
from htf.models.encoder import GraphEncoder

from .encoders import SpaceTimeEncoder
from .heads import BallPointer, MLPHead, RolloutHead
from .inputs import DampedVelocity, KinEncoder, N_NODE_KIN
from .refine import RefineHRM
from .temporal import TemporalHRM, TemporalLSTM


class CandidateForecaster(nn.Module):
    """encoder -> core -> head, with optional kinematic inputs/anchor and ball pointer."""

    def __init__(self, core: str = "b3", kin: bool = False, st: bool = False, rollout: bool = False,
                 pointer: bool = False, d: int = 128):
        super().__init__()
        extra = {"n_node_features": N_NODE_KIN} if kin else {}
        encoder = (SpaceTimeEncoder if st else GraphEncoder)(d=d, **extra)
        self.encoder = KinEncoder(encoder) if kin else encoder
        self.core = CORES[core](d)
        self.head = RolloutHead(d) if rollout else MLPHead(self.core.d_out, d)
        self.anchor = DampedVelocity() if kin else None
        if kin:
            self.head.zero_init()        # the untrained model is exactly the damped-velocity forecast
        self.pointer = BallPointer(d) if pointer else None

    def forward_all(self, batch: dict) -> list:
        zs = self.core(self.encoder(batch), batch)
        zs = [zs] if torch.is_tensor(zs) else list(zs)
        anchor = None if self.anchor is None else self.anchor(batch)
        out = []
        for z in zs:
            pos = self.head(z, batch, anchor)
            out.append(pos if self.pointer is None else self.pointer(pos, z, batch))
        return out

    def forward(self, batch: dict) -> torch.Tensor:
        return self.forward_all(batch)[-1]


@dataclass(frozen=True)
class Spec:
    note: str
    cores: tuple                      # allowed --core values, default first
    options: dict | None = None       # CandidateForecaster options; None = built specially


ANY = ("b3", "lstm", "hrm")
MODELS = {
    "b3": Spec("control: graph encoder, no core", ("b3",)),
    "lstm": Spec("control: LSTM core", ("lstm",)),
    "hrm": Spec("control: HRM core", ("hrm",)),
    "hrm_hist": Spec("control: HRM core + slot history", ("hrm",)),
    "kin": Spec("local inputs in metres, damped-velocity anchor", ANY, {"kin": True}),
    "pointer": Spec("ball forecast points at players' forecasts", ANY, {"pointer": True}),
    "st": Spec("space-time attention encoder instead of GAT + GRU", ANY, {"st": True}),
    "refine": Spec("HRM + history whose segments refine their own forecast", ("hrm",)),
    "rollout": Spec("1 s chunks with message passing at predicted positions", ANY, {"rollout": True}),
    "thrm": Spec("temporal HRM: low level every frame, high level every 1 s, through the forecast", ("hrm",)),
    "thrm_flat": Spec("temporal HRM with the high level every frame (control: no separate timescale)", ("hrm",)),
    "tlstm": Spec("temporal LSTM on the same per-frame pipeline (control)", ("lstm",)),
    "thrm2": Spec("temporal HRM v2: damped-velocity start, local low-level attention", ("hrm",)),
    "thrm2_flat": Spec("temporal HRM v2, high level every frame (control)", ("hrm",)),
    "tlstm2": Spec("temporal LSTM v2: damped-velocity start (control)", ("lstm",)),
    "combo": Spec("kin + st + rollout + pointer", ANY,
                  {"kin": True, "st": True, "rollout": True, "pointer": True}),
}


def resolve_core(model: str, core: str | None = None) -> str:
    """The core `model` will use; ValueError for an unknown model or a core it doesn't allow."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {', '.join(MODELS)}")
    allowed = MODELS[model].cores
    core = core or allowed[0]
    if core not in allowed:
        raise ValueError(f"model {model!r} supports --core {' | '.join(allowed)}, not {core!r}")
    return core


def build(model: str, core: str | None = None) -> nn.Module:
    core = resolve_core(model, core)
    if MODELS[model].options is not None:
        return CandidateForecaster(core, **MODELS[model].options)
    if model == "refine":
        return RefineHRM(GraphEncoder(d=128))
    if model in ("thrm", "thrm_flat"):
        return TemporalHRM(period=5 if model == "thrm" else 1)
    if model == "tlstm":
        return TemporalLSTM()
    if model in ("thrm2", "thrm2_flat"):
        return TemporalHRM(period=5 if model == "thrm2" else 1, anchor=True, local=True)
    if model == "tlstm2":
        return TemporalLSTM(anchor=True)
    return build_model(core, core_kw={"history": True} if model == "hrm_hist" else None)


def variants() -> list:
    """Every (model, core) pair."""
    return [(m, c) for m, spec in MODELS.items() for c in spec.cores]
