"""Sanity check: a model should drive the loss on one fixed batch far below constant velocity.

    python3 scripts/overfit_batch.py [--core b3] [--steps 300]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from htf.baselines import constant_velocity  # noqa: E402
from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.metrics import masked_ade_loss  # noqa: E402
from htf.models import build_model, to_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="b3")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                    "cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(0)
    batch = next(iter(make_loader(SoccerWindows(split="train"), batch_size=args.batch_size, shuffle=True)))
    cv = masked_ade_loss(constant_velocity(batch), batch["y_fut"], batch["mask_fut"]).item()
    batch = to_device(batch, args.device)
    model = build_model(args.core).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.core}: {n_params / 1e3:.0f}k parameters on {args.device}; constant velocity = {cv:.2f} m")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        loss = masked_ade_loss(model(batch), batch["y_fut"], batch["mask_fut"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % 50 == 0:
            print(f"step {step:4d}  loss {loss.item():6.3f} m  ({(time.time() - t0) / step * 1e3:.0f} ms/step)")
    ok = loss.item() < 0.5 * cv
    print("overfits one batch:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
