"""Train any core on top of the shared encoder; select on val only.

    python3 htf/train.py --core b3 --seed 0
    python3 htf/train.py --core b3 --epochs 1            # smoke test
    python3 htf/train.py --core b3 --max-minutes 9       # stop starting new epochs after 9 minutes
    python3 htf/train.py --core hrm --one-step-grad      # HRM with the one-step gradient
    python3 htf/train.py --core hrm --segments 1         # ablation A2: no refinement (M = 1)
    python3 htf/train.py --core hrm --history            # high-level slots read the raw 4 s history

Trains on `train` (with y-reflection augmentation), validates on `val` every epoch, keeps the epoch
with the lowest player ADE@4s on `val`, and stops after `--patience` epochs without improvement.
`test` and `metrica` are never loaded here. Multi-segment cores (HRM) are trained on the mean
loss over segments and evaluated on the last.

Compare cores at a fixed number of epochs (`--epochs E`), not with `--max-minutes`: a time cap
gives slower cores fewer epochs. See findings.md. Outputs go to runs/<core>_s<seed>/:
best.pt, history.json, final_val.txt. The core is picked by name from `htf.models.CORES`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from htf.baselines import constant_velocity  # noqa: E402
from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.metrics import ErrorMeter, format_table  # noqa: E402
from htf.models import CORES, build_model, to_device, training_loss  # noqa: E402

SELECT = ("player", "all")
SELECT_KEY = "ADE@4s"


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    meter = ErrorMeter()
    for batch in loader:
        meter.update(model(to_device(batch, device)), batch)
    return meter.compute()


def b2_on(loader) -> dict:
    meter = ErrorMeter()
    for batch in loader:
        meter.update(constant_velocity(batch), batch)
    return meter.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="b3", choices=sorted(CORES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-minutes", type=float, default=None, help="don't start a new epoch after this long")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default=None, help="default: runs/<core>_s<seed>")
    ap.add_argument("--segments", type=int, default=None, help="HRM: training segments M (default 4)")
    ap.add_argument("--one-step-grad", action="store_true", help="HRM: one-step gradient instead of full backprop")
    ap.add_argument("--history", action="store_true", help="HRM: high-level slots also read the raw 4 s history")
    args = ap.parse_args()
    core_kw = {}
    if args.segments is not None:
        core_kw["n_segments"] = args.segments
    if args.one_step_grad:
        core_kw["one_step_grad"] = True
    if args.history:
        core_kw["history"] = True
    if core_kw and args.core != "hrm":
        ap.error("--segments, --one-step-grad and --history only apply to --core hrm")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out or Path(__file__).resolve().parents[1] / "runs" / f"{args.core}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(SoccerWindows(split="train", augment=True), batch_size=args.batch_size, shuffle=True)
    val_loader = make_loader(SoccerWindows(split="val"), batch_size=256, shuffle=False)

    b2 = b2_on(val_loader)
    print("B2 constant velocity on val (metres)\n" + format_table(b2) + "\n", flush=True)

    model = build_model(args.core, core_kw=core_kw).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"{args.core}: {n_params / 1e3:.0f}k parameters on {args.device}, "
          f"{len(train_loader)} steps/epoch, seed {args.seed}\n", flush=True)

    history, best, bad = [], float("inf"), 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for batch in train_loader:
            batch = to_device(batch, args.device)
            loss = training_loss(model, batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at epoch {epoch}, step {n}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            total, n = total + loss.item(), n + 1

        val = evaluate(model, val_loader, args.device)
        score = val[SELECT][SELECT_KEY]
        improved = score < best
        if improved:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val": score}, out / "best.pt")
            (out / "final_val.txt").write_text(f"epoch {epoch}\n" + format_table(val) + "\n")
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": total / n,
                        "val": {f"{a}/{p}": row for (a, p), row in val.items()}})
        (out / "history.json").write_text(json.dumps(history, indent=1))
        p = val[SELECT]
        print(f"epoch {epoch:2d}  train {total / n:5.2f} m  val player ADE@4s {p['ADE@4s']:5.2f}  "
              f"FDE@4s {p['FDE@4s']:5.2f}  ball FDE@4s {val[('ball', 'all')]['FDE@4s']:5.2f}  "
              f"({time.time() - t0:3.0f}s){'  *best*' if improved else ''}", flush=True)

        if bad >= args.patience:
            print(f"no improvement for {args.patience} epochs; stopping")
            break
        if args.max_minutes and (time.time() - t_start) / 60 + (time.time() - t0) / 60 > args.max_minutes:
            print(f"time budget of {args.max_minutes} min reached; stopping")
            break

    ckpt = torch.load(out / "best.pt", map_location=args.device)
    model.load_state_dict(ckpt["model"])
    val = evaluate(model, val_loader, args.device)
    print(f"\nbest epoch {ckpt['epoch']}: {args.core} vs B2 on val (metres)")
    print(format_table(val))
    for key in ("ADE@4s", "FDE@4s"):
        for agent in ("player", "ball"):
            a, c = val[(agent, "all")][key], b2[(agent, "all")][key]
            print(f"{agent:6s} {key}: {args.core} {a:5.2f} vs B2 {c:5.2f}  -> {'BEATS B2' if a < c else 'does not beat B2'}")


if __name__ == "__main__":
    main()
