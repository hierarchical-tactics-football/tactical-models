"""Shape, masking and agent-order checks for the encoder -> core -> decoder stack.

    python3 tests/test_models.py        (or: pytest tests)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.models import CORES, build_model  # noqa: E402

PER_AGENT = {"x_obs": 2, "mask_obs": 2, "obs_pos": 2, "y_fut": 2, "mask_fut": 2,
             "last_pos": 1, "agent_type": 1, "team": 1, "role": 1}   # key -> agent dim


def _batch(n=8):
    torch.manual_seed(0)
    return next(iter(make_loader(SoccerWindows(split="val"), batch_size=n, shuffle=True)))


def _model(core="b3"):
    torch.manual_seed(0)
    return build_model(core).eval()


def test_shapes():
    for core in CORES:
        batch, model = _batch(), _model(core)
        x = model.encoder(batch)
        assert x.shape == (8, 23, 128)
        zs = model.core(x, batch)
        for z in ([zs] if torch.is_tensor(zs) else zs):
            assert z.shape == (8, 23, model.core.d_out)
        pred = model(batch)
        assert pred.shape == batch["y_fut"].shape and torch.isfinite(pred).all()


def test_agent_order_equivariance():
    for core in CORES:
        batch, model = _batch(), _model(core)
        perm = torch.randperm(23)
        shuffled = {k: v.index_select(PER_AGENT[k], perm) if k in PER_AGENT else v for k, v in batch.items()}
        with torch.no_grad():
            a, b = model(batch), model(shuffled)
        assert torch.allclose(a[:, :, perm], b, atol=1e-4), (a[:, :, perm] - b).abs().max()


def test_missing_agents_are_ignored():
    """Hiding an agent, then changing its features, must not change anyone else's forecast."""
    for core in CORES:
        batch, model = _batch(), _model(core)
        hidden = dict(batch)
        hidden["mask_obs"] = batch["mask_obs"].clone()
        hidden["mask_obs"][:, :, 3] = False
        noisy = dict(hidden)
        noisy["x_obs"], noisy["obs_pos"] = batch["x_obs"].clone(), batch["obs_pos"].clone()
        noisy["x_obs"][:, :, 3] += 5.0
        noisy["obs_pos"][:, :, 3] += 20.0
        with torch.no_grad():
            a, b = model(hidden), model(noisy)
            x = model.encoder(hidden)
        keep = torch.arange(23) != 3
        assert torch.allclose(a[:, :, keep], b[:, :, keep], atol=1e-5)
        assert (x[:, 3] == 0).all()                     # never-tracked agent has a zero representation
        zs = model.core(x, hidden)
        for z in ([zs] if torch.is_tensor(zs) else zs):
            assert (z[:, 3] == 0).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
