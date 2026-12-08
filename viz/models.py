"""Load a trained model from its run folder and forecast windows with it.

    model, label = load_run("runs/cand_kin_b3_s0")      # any run written by htf/train.py or
    pred = forecast(model, item)                        # candidate_architectures/train.py

Checkpoints don't record which data version they were trained on. Use the same data version
(HTF_DATA_ROOT) the run was trained with: data v2 changed the velocity inputs and normalization.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from htf.baselines import constant_velocity
from htf.data import collate
from htf.models import build_model, model_kwargs


def load_run(run_dir, device: str = "cpu", checkpoint: str = "best.pt"):
    """(model in eval mode, label) from a run folder."""
    run_dir = Path(run_dir)
    ckpt = torch.load(run_dir / checkpoint, map_location=device)
    args = ckpt["args"]
    if args.get("model"):                                   # candidate_architectures/train.py
        from candidate_architectures.registry import build
        model = build(args["model"], args.get("core"))
        label = args["model"] if args["model"] in ("b3", "lstm", "hrm") else f"{args['model']} ({args['core']})"
    else:                                                   # htf/train.py
        core_kw, encoder_kw = model_kwargs(args)
        model = build_model(args["core"], core_kw=core_kw, **encoder_kw)
        extras = [k for k in ("history", "temporal_read", "context", "one_step_grad") if args.get(k)]
        label = args["core"] + (f" + {', '.join(extras)}" if extras else "")
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), f"{label}, epoch {ckpt.get('epoch', '?')}"


def as_batch(item: dict) -> dict:
    """A loader item (no batch axis) as a batch of one."""
    return collate([{k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in item.items()}])


@torch.no_grad()
def forecast(model, item_or_batch: dict, device: str = "cpu") -> np.ndarray:
    """(20, 23, 2) metres for one item, or (B, 20, 23, 2) for a batch."""
    batch = item_or_batch if item_or_batch["x_obs"].ndim == 4 else as_batch(item_or_batch)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    pred = model(batch).float().cpu().numpy()
    return pred if item_or_batch["x_obs"].ndim == 4 else pred[0]


def constant_velocity_forecast(item: dict) -> np.ndarray:
    """B2 (velocity over the last 0.4 s) for one item: (20, 23, 2) metres."""
    return constant_velocity(as_batch(item))[0].numpy()
