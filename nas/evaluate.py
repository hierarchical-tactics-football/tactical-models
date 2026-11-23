"""Train one (genome, core) trial up to a given epoch, with checkpoint and resume.

    loaders = make_loaders()
    result = train_trial(genome, "hrm", until_epoch=15, trial_dir=Path("nas/runs/A/c0003_hrm"),
                         loaders=loaders, seed=123, device="mps")

Same training as `htf/train.py`: AdamW, gradient clipping 1.0, `training_loss` (deep
supervision for HRM), y-reflection augmentation on train, evaluation on `val` every epoch.
Differences, all for the search:
- Epochs are selected by fitness f (players and ball, below), not player ADE alone.
- Every epoch writes `last.pt` (model, optimizer, scheduler, history) atomically, so a trial can
  stop after any epoch and continue later; `train_trial` resumes from it when called again.
- Each epoch reseeds torch, numpy (augmentation) and the shuffle order from (seed, epoch), so a
  resumed trial repeats the uninterrupted one exactly on CPU (MPS/CUDA kernels can still differ
  slightly).
- The cosine schedule always spans `FULL_EPOCHS`, so continuing a promoted trial from rung 1 to
  rung 2 trains exactly as if it had run to rung 2 directly.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.metrics import ErrorMeter  # noqa: E402
from htf.models import to_device, training_loss  # noqa: E402

from .space import build  # noqa: E402

REF_PLAYER, REF_BALL = 1.85, 7.90      # B3, 3-seed mean player / ball ADE@4s on val (findings.md)
FULL_EPOCHS = 60
CLIP = 1.0


def fitness(player_ade: float, ball_ade: float) -> float:
    """f = ½ (player ADE@4s / 1.85 + ball ADE@4s / 7.90); B3 ≈ 1.0, lower is better."""
    return 0.5 * (player_ade / REF_PLAYER + ball_ade / REF_BALL)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_loaders(batch_size: int = 64, limit_train: int | None = None, limit_val: int | None = None):
    """(train dataset, val loader). `limit_*` keep only the first windows, for smoke tests."""
    train = SoccerWindows(split="train", augment=True)
    val = SoccerWindows(split="val")
    if limit_train:
        train = torch.utils.data.Subset(train, range(min(limit_train, len(train))))
    if limit_val:
        val = torch.utils.data.Subset(val, range(min(limit_val, len(val))))
    return {"train": train, "val": make_loader(val, batch_size=256, shuffle=False), "batch_size": batch_size}


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    meter = ErrorMeter()
    for batch in loader:
        meter.update(model(to_device(batch, device)), batch)
    val = meter.compute()
    row = {f"{agent}_{phase}_{key}": float(val[(agent, phase)][key])
           for agent in ("player", "ball") for phase in ("all", "transition", "settled")
           for key in ("ADE@4s", "FDE@4s")}
    row["f"] = fitness(row["player_all_ADE@4s"], row["ball_all_ADE@4s"])
    return row


def _scheduler(opt, genome, steps_per_epoch):
    if genome["lr_schedule"] == "none":
        return None
    warmup, total = steps_per_epoch, FULL_EPOCHS * steps_per_epoch
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else
        0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))


def _save_atomic(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def best_so_far(history: list, until_epoch: int | None = None) -> dict | None:
    """The epoch row with the lowest f among epochs <= until_epoch."""
    rows = [h for h in history if until_epoch is None or h["epoch"] <= until_epoch]
    return min(rows, key=lambda h: h["f"]) if rows else None


def train_trial(genome: dict, core: str, until_epoch: int, trial_dir: Path, loaders: dict, seed: int,
                device: str | None = None, patience: int | None = None, deadline: float | None = None,
                max_steps: int | None = None, log=print) -> dict:
    """Train (or continue training) one trial until `until_epoch`, early stopping, or `deadline`.

    Returns {"status": "done" | "stopped" | "paused", "epoch", "history", "best", "params",
    "s_per_epoch"}. "stopped" = early stopping (patience epochs without a lower f) ended it;
    "paused" = the wall-clock `deadline` (time.time() value) passed, call again to continue.
    `max_steps` caps optimizer steps per epoch (smoke tests only).
    """
    device = device or default_device()
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = trial_dir / "last.pt"

    torch.manual_seed(seed)
    model = build(genome, core).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=genome["lr"], weight_decay=genome["weight_decay"])
    generator = torch.Generator()
    train_loader = make_loader(loaders["train"], batch_size=loaders["batch_size"], shuffle=True,
                               generator=generator)
    steps = len(train_loader) if max_steps is None else min(max_steps, len(train_loader))
    sched = _scheduler(opt, genome, steps)
    state = {"epoch": 0, "history": [], "bad": 0, "stopped": False}

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        if sched is not None:
            sched.load_state_dict(ckpt["sched"])
        state = ckpt["state"]

    def result(status):
        hist = state["history"]
        times = [h["seconds"] for h in hist]
        return {"status": status, "epoch": state["epoch"], "history": hist, "best": best_so_far(hist),
                "params": n_params, "s_per_epoch": float(np.mean(times)) if times else None}

    if state["stopped"]:
        return result("stopped")
    while state["epoch"] < until_epoch:
        if deadline is not None and time.time() > deadline:
            return result("paused")
        epoch = state["epoch"] + 1
        epoch_seed = seed * 1000 + epoch
        torch.manual_seed(epoch_seed)
        np.random.seed(epoch_seed % 2**32)
        random.seed(epoch_seed)
        generator.manual_seed(epoch_seed)

        model.train()
        t0, total, n = time.time(), 0.0, 0
        for batch in train_loader:
            if n >= steps:
                break
            loss = training_loss(model, to_device(batch, device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss in {trial_dir.name}, epoch {epoch}, step {n}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            if sched is not None:
                sched.step()
            total, n = total + loss.item(), n + 1

        row = {"epoch": epoch, "train_loss": total / max(n, 1), **evaluate(model, loaders["val"], device)}
        row["seconds"] = time.time() - t0
        prev = best_so_far(state["history"])
        state["bad"] = 0 if prev is None or row["f"] < prev["f"] else state["bad"] + 1
        state["history"].append(row)
        state["epoch"] = epoch
        if patience is not None and state["bad"] >= patience:
            state["stopped"] = True
        _save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                      "sched": sched.state_dict() if sched is not None else None,
                      "state": state, "genome": genome, "core": core, "seed": seed}, ckpt_path)
        (trial_dir / "history.json").write_text(json.dumps(state["history"], indent=1))
        log(f"  {trial_dir.name} epoch {epoch:2d}  train {row['train_loss']:5.2f}  "
            f"player {row['player_all_ADE@4s']:.3f}  ball {row['ball_all_ADE@4s']:.3f}  "
            f"f {row['f']:.4f}  ({row['seconds']:.0f}s)")
        if state["stopped"]:
            return result("stopped")
    return result("done")
