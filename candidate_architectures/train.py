"""Train any candidate architecture (or control); one script, the model picked by name.

    python3 -m candidate_architectures.train --list
    python3 -m candidate_architectures.train --model kin                    # its default core (b3)
    python3 -m candidate_architectures.train --model kin --core hrm         # same change, HRM core
    python3 -m candidate_architectures.train --model st --max-minutes 60    # stop after ~60 min
    python3 -m candidate_architectures.train --model st                     # same command resumes
    python3 -m candidate_architectures.train --model refine --smoke         # seconds; nothing kept

Same recipe as `htf/train.py`: AdamW, gradient clipping, y-reflection augmentation, `val` every
epoch, best epoch = lowest player ADE@4s, early stopping after `--patience` epochs, and the same
history.json format. `test` and `metrica` are never loaded. One difference: shuffling and
augmentation are reseeded each epoch from (seed, epoch), so a resumed run repeats an uninterrupted
one (exactly on CPU; MPS kernels can differ slightly).

Output: runs/cand_<model>_<core>_s<seed>/ with last.pt and prev.pt (resume), best.pt, history.json
and final_val.txt. A run can't be resumed on another type of device. Compare models with `python3 -m candidate_architectures.compare` at a matched
epoch, never by time. On a Mac, training keeps the machine awake (caffeinate).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from htf.data import SoccerWindows, make_loader
from htf.metrics import format_table
from htf.models import to_device, training_loss
from htf.train import SELECT, SELECT_KEY, default_device, evaluate

from .registry import MODELS, build, resolve_core, variants

ROOT = Path(__file__).resolve().parents[1]
# settings that define a run; a resume with different ones is refused
MATCHED = ("model", "core", "seed", "lr", "weight_decay", "batch_size", "clip", "max_steps",
           "limit_train", "limit_val")


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_last(obj, out: Path) -> None:
    """Write last.pt, keeping the one before as prev.pt: a killed server can truncate a file on Drive."""
    tmp, last = out / "last.tmp", out / "last.pt"
    torch.save(obj, tmp)
    if last.exists():
        os.replace(last, out / "prev.pt")
    os.replace(tmp, last)


def load_last(out: Path, device, log=print):
    """The newest readable checkpoint in `out`, or None if there is none. Unreadable ones are removed
    only after an older one has loaded; if none loads, stop rather than silently restart."""
    found = [p for p in (out / "last.pt", out / "prev.pt") if p.exists()]
    broken = []
    for path in found:
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except Exception as err:      # a truncated file raises different errors across torch versions
            log(f"{path} is unreadable ({type(err).__name__})")
            broken.append(path)
            continue
        for bad in broken:
            bad.unlink()
        return ckpt
    if found:
        raise SystemExit(f"no readable checkpoint in {out}; move the folder away to start again")
    return None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def train(args, log=print) -> dict:
    """Train or resume; returns {"history", "best", "status"}."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "best.pt"

    seed_everything(args.seed)
    model = build(args.model, args.core).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    state = {"epoch": 0, "history": [], "best": float("inf"), "bad": 0}
    ckpt = load_last(out, args.device, log)
    if ckpt is not None:
        diff = [k for k in MATCHED if ckpt["args"][k] != getattr(args, k)]
        old_device = torch.device(ckpt["args"].get("device", args.device)).type
        if old_device != torch.device(args.device).type:
            diff.append("device")       # never mix devices within one run
        if diff:
            raise SystemExit(f"{out} holds a run with other settings: " + ", ".join(
                f"{k} {ckpt['args'].get(k)!r} (now {getattr(args, k)!r})" for k in diff) + ". Use another --out.")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        state = ckpt["state"]
        log(f"resuming {out.name} after epoch {state['epoch']}")

    train_set, val_set = SoccerWindows(split="train", augment=True), SoccerWindows(split="val")
    if args.limit_train:
        train_set = Subset(train_set, range(min(args.limit_train, len(train_set))))
    if args.limit_val:
        val_set = Subset(val_set, range(min(args.limit_val, len(val_set))))
    generator = torch.Generator()
    train_loader = make_loader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = make_loader(val_set, batch_size=args.val_batch_size, shuffle=False)
    steps = min(args.max_steps or len(train_loader), len(train_loader))
    n_params = sum(p.numel() for p in model.parameters())
    log(f"{args.model} (core {args.core}): {n_params / 1e3:.0f}k parameters on {args.device}, "
        f"{steps} steps/epoch, seed {args.seed} -> {out}")

    t_start, status = time.time(), "epochs reached"
    while state["epoch"] < args.epochs:
        if state["bad"] >= args.patience:
            status = f"no improvement for {args.patience} epochs"
            break
        if args.max_minutes and state["history"]:
            expected = state["history"][-1]["seconds"]
            if time.time() - t_start + expected > 60 * args.max_minutes:
                status = f"time budget of {args.max_minutes:g} min reached; same command resumes"
                break
        epoch, t0 = state["epoch"] + 1, time.time()
        seed_everything(args.seed * 1000 + epoch)
        generator.manual_seed(args.seed * 1000 + epoch)
        model.train()
        total = 0.0
        for n, batch in enumerate(train_loader):
            if n >= steps:
                break
            loss = training_loss(model, to_device(batch, args.device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at epoch {epoch}, step {n}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            total += loss.item()

        val = evaluate(model, val_loader, args.device)
        score = val[SELECT][SELECT_KEY]
        if not math.isfinite(score):
            raise RuntimeError(f"non-finite val error at epoch {epoch}")
        improved = score < state["best"]
        state["best"], state["bad"] = (score, 0) if improved else (state["best"], state["bad"] + 1)
        state["epoch"] = epoch
        state["history"].append({"epoch": epoch, "train_loss": total / steps, "seconds": time.time() - t0,
                                 "val": {f"{a}/{p}": row for (a, p), row in val.items()}})
        if improved:
            save_atomic({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val": score}, best_path)
            (out / "final_val.txt").write_text(f"epoch {epoch}\n" + format_table(val) + "\n")
        save_last({"model": model.state_dict(), "opt": opt.state_dict(), "state": state, "args": vars(args)}, out)
        (out / "history.json").write_text(json.dumps(state["history"], indent=1))
        log(f"epoch {epoch:2d}  train {total / steps:5.2f} m  val player ADE@4s {score:5.2f}  "
            f"ball ADE@4s {val[('ball', 'all')][SELECT_KEY]:5.2f}  "
            f"({state['history'][-1]['seconds']:3.0f}s){'  *best*' if improved else ''}")
    log(f"stopped: {status}. Best player ADE@4s {state['best']:.3f} m")
    return {"history": state["history"], "best": state["best"], "status": status}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="one of: " + ", ".join(MODELS))
    ap.add_argument("--core", default=None, help="b3 | lstm | hrm, where the model allows it (see --list)")
    ap.add_argument("--list", action="store_true", help="print models, cores and parameter counts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--val-batch-size", type=int, default=256)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-minutes", type=float, default=None, help="don't start an epoch that would pass this")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="folder for run folders (Drive on Colab)")
    ap.add_argument("--out", default=None, help="default: <runs-root>/cand_<model>_<core>_s<seed>")
    ap.add_argument("--smoke", action="store_true", help="2 epochs x 3 steps on a small slice, in a temporary folder")
    ap.add_argument("--max-steps", type=int, default=None, help=argparse.SUPPRESS)      # tests
    ap.add_argument("--limit-train", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--limit-val", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.list:
        return args
    if not args.model:
        ap.error("--model is required (or --list)")
    try:
        args.core = resolve_core(args.model, args.core)
    except ValueError as err:
        ap.error(str(err))
    if args.smoke:
        args.epochs, args.max_steps, args.limit_train, args.limit_val = 2, 3, 256, 256
        args.max_minutes = None
    if args.out is None and not args.smoke:
        args.out = str(Path(args.runs_root) / f"cand_{args.model}_{args.core}_s{args.seed}")
    return args


def main(argv=None):
    args = parse(argv)
    if args.list:
        for m, c in variants():
            n = sum(p.numel() for p in build(m, c).parameters())
            default = " (default)" if MODELS[m].cores[0] == c and len(MODELS[m].cores) > 1 else ""
            print(f"{m:9s} --core {c:5s}{default:10s} {n / 1e3:5.0f}k  {MODELS[m].note}")
        return
    if args.smoke:
        tmp = args.out or tempfile.mkdtemp(prefix="cand_smoke_")
        args.out, keep = tmp, args.out is not None
        try:
            result = train(args, log=lambda msg: print(msg, flush=True))
            assert len(json.loads((Path(tmp) / "history.json").read_text())) == len(result["history"]) == 2
            print(f"SMOKE OK {args.model} {args.core}")
        finally:
            if not keep:
                shutil.rmtree(tmp, ignore_errors=True)
        return
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
    train(args, log=lambda msg: print(msg, flush=True))


if __name__ == "__main__":
    main()
