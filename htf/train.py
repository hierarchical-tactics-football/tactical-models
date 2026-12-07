"""Train any core on top of the shared encoder; select on val only.

    python3 htf/train.py --core b3 --seed 0
    python3 htf/train.py --core b3 --epochs 1            # smoke test
    python3 htf/train.py --core b3 --max-minutes 9       # stop starting new epochs after 9 minutes
    python3 htf/train.py --core hrm --one-step-grad      # HRM with the one-step gradient
    python3 htf/train.py --core hrm --segments 1         # ablation A2: no refinement (M = 1)
    python3 htf/train.py --core hrm --history            # high-level slots read the raw 4 s history
    python3 htf/train.py --core b3 --history             # control: B3 with the same history read
    python3 htf/train.py --core lstm --temporal-read     # encoder options work with any core (also --context)
    python3 htf/train.py --core hrm --lr-schedule cosine --cycles 3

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
import math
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
from htf.models import CORES, build_model, model_kwargs, to_device, training_loss  # noqa: E402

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
    ap.add_argument("--cycles", type=int, default=None, help="HRM: high-level cycles N_c (default 2)")
    ap.add_argument("--t-steps", type=int, default=None, help="HRM: low-level steps per cycle T (default 4)")
    ap.add_argument("--temporal-read", action="store_true",
                    help="encoder: x̃ also attends over each agent's per-step GRU states (any core)")
    ap.add_argument("--context", action="store_true", help="encoder: add a match-context embedding to x̃ (any core)")
    ap.add_argument("--lr-schedule", default="none", choices=["none", "cosine"],
                    help="cosine: 1 epoch linear warmup, then cosine to 0 over --epochs, stepped per batch")
    ap.add_argument("--history", action="store_true",
                    help="HRM: high-level slots read the raw 4 s history; B3: each agent reads its slot's history (control)")
    ap.add_argument("--train-matches", nargs="+", default=None, metavar="KEY",
                    help="train on these match keys only (e.g. dfl_J03WMX dfl_J03WOH) instead of the "
                         "train split; val is unchanged. Norm stats still come from all 5 train matches")
    args = ap.parse_args()
    core_kw, encoder_kw = model_kwargs(vars(args))
    hrm_only = {"n_segments", "one_step_grad", "n_cycles", "t_steps"}
    if args.core != "hrm" and (set(core_kw) & hrm_only or (args.history and args.core != "b3")):
        ap.error("--segments, --one-step-grad, --cycles, --t-steps only apply to --core hrm; --history to hrm and b3")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out or Path(__file__).resolve().parents[1] / "runs" / f"{args.core}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    train_ds = SoccerWindows(split="train", augment=True)
    if args.train_matches:
        unknown = set(args.train_matches) - set(train_ds.keys)
        if unknown:
            ap.error(f"--train-matches must be training matches {train_ds.keys}; got {sorted(unknown)}")
        train_ds = SoccerWindows(split=args.train_matches, augment=True)
    train_loader = make_loader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = make_loader(SoccerWindows(split="val"), batch_size=256, shuffle=False)

    b2 = b2_on(val_loader)
    print("B2 constant velocity on val (metres)\n" + format_table(b2) + "\n", flush=True)

    model = build_model(args.core, core_kw=core_kw, **encoder_kw).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = None
    if args.lr_schedule == "cosine":
        warmup, total_steps = len(train_loader), args.epochs * len(train_loader)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                                  0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))))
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
            if sched is not None:
                sched.step()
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
