"""Encoder -> core -> decoder. Build a model with `build_model("b3" | "lstm" | "hrm")`."""

from __future__ import annotations

import torch
from torch import nn

from htf.metrics import masked_ade_loss

from .cores import Core, HRMCore, IdentityCore, LSTMCore
from .decoder import Decoder
from .encoder import GraphEncoder

CORES = {"b3": IdentityCore, "lstm": LSTMCore, "hrm": HRMCore}


class Forecaster(nn.Module):
    """forecast (B, 20, N, 2) in metres = last_pos + cumsum(decoder(core(encoder(batch))))."""

    def __init__(self, encoder: GraphEncoder, core: Core, decoder: Decoder):
        super().__init__()
        self.encoder, self.core, self.decoder = encoder, core, decoder

    def forward_all(self, batch: dict) -> list:
        """One forecast per core output: a list of length 1, or M for a multi-segment core."""
        zs = self.core(self.encoder(batch), batch)
        zs = [zs] if torch.is_tensor(zs) else list(zs)
        last = batch["last_pos"].unsqueeze(1)
        return [last + self.decoder(z).cumsum(dim=1) for z in zs]

    def forward(self, batch: dict) -> torch.Tensor:
        """The final forecast (last segment), used for evaluation."""
        return self.forward_all(batch)[-1]


def training_loss(model: Forecaster, batch: dict) -> torch.Tensor:
    """Masked ADE in metres, averaged over the core's segments (deep supervision)."""
    preds = model.forward_all(batch)
    return sum(masked_ade_loss(p, batch["y_fut"], batch["mask_fut"]) for p in preds) / len(preds)


def build_model(core: str = "b3", d: int = 128, core_kw: dict | None = None, **encoder_kw) -> Forecaster:
    """`core_kw` goes to the core, e.g. {"one_step_grad": True, "n_segments_eval": 8} for HRM."""
    encoder = GraphEncoder(d=d, **encoder_kw)
    core_module = CORES[core](d, **(core_kw or {}))
    return Forecaster(encoder, core_module, Decoder(d_in=core_module.d_out, d_hidden=d))


def model_kwargs(args: dict) -> tuple[dict, dict]:
    """(core_kw, encoder_kw) from train.py's arguments (a checkpoint's `args`, or vars(argparse))."""
    core_kw, encoder_kw = {}, {}
    for flag, key in (("segments", "n_segments"), ("cycles", "n_cycles"), ("t_steps", "t_steps")):
        if args.get(flag) is not None:
            core_kw[key] = args[flag]
    for flag in ("one_step_grad", "history"):
        if args.get(flag):
            core_kw[flag] = True
    for flag in ("temporal_read", "context"):
        if args.get(flag):
            encoder_kw[flag] = True
    return core_kw, encoder_kw


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
