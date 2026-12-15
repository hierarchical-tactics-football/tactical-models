"""Check that every model trains correctly on this device, and how fast.

    python3 -m candidate_architectures.check_device                 # cuda, else mps, else cpu
    python3 -m candidate_architectures.check_device --models kin st --out check.json

For each (model, core): a smoke training run, the loss against CPU, and seconds per full training
step (batch 64, after warm-up). Plus loader time and a resume check. The speed-up is against this
project's M2 MPS numbers (MPS below). Exits 1 if anything fails.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

from htf.data import SoccerWindows, make_loader
from htf.models import to_device, training_loss
from htf.train import default_device

from . import train as T
from .registry import build, variants

# s/step on the M2 (MPS, batch 64), 2026-11-29
MPS = {"b3 b3": .28, "lstm lstm": .34, "hrm hrm": .43, "hrm_hist hrm": .45, "kin b3": .28, "kin lstm": .35,
       "kin hrm": .43, "pointer b3": .28, "pointer lstm": .35, "pointer hrm": .44, "st b3": .39, "st lstm": .45,
       "st hrm": .54, "refine hrm": .47, "rollout b3": .30, "rollout lstm": .37, "rollout hrm": .53,
       "combo b3": .42, "combo lstm": .49, "combo hrm": .66,
       "thrm hrm": .76, "thrm_flat hrm": .82, "tlstm lstm": .70}                      # 2026-12-08
TOLERANCE = 1e-4      # |loss on this device - loss on CPU|, metres
WARMUP, TIMED = 4, 8


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def peak_gb(device):
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    return torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else float("nan")


def check(model, core, device, small, batches) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        T.main(["--model", model, "--core", core, "--smoke", "--device", device])
    torch.manual_seed(0)
    net = build(model, core)
    with torch.no_grad():
        ref = training_loss(net, small).item()
        net = net.to(device)
        diff = abs(training_loss(net, to_device(small, device)).item() - ref)
    if not diff < TOLERANCE:
        raise AssertionError(f"loss differs from CPU by {diff:.1e} m")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    opt, times = torch.optim.AdamW(net.parameters(), lr=3e-4), []
    for i in range(WARMUP + TIMED):
        batch = to_device(batches[i % len(batches)], device)
        sync(device)
        t = time.perf_counter()
        loss = training_loss(net, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sync(device)
        times.append(time.perf_counter() - t)
    return {"diff": diff, "s_per_step": sorted(times[WARMUP:])[TIMED // 2], "gb": peak_gb(device)}


def check_resume(device) -> float:
    """|val player ADE: 2 epochs straight - 1 epoch, then resumed|, metres."""
    base = ["--model", "combo", "--device", device, "--max-steps", "3", "--limit-train", "256", "--limit-val", "128"]
    quiet = lambda msg: None  # noqa: E731
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        straight = T.train(T.parse(base + ["--epochs", "2", "--out", a]), log=quiet)
        T.train(T.parse(base + ["--epochs", "1", "--out", b]), log=quiet)
        resumed = T.train(T.parse(base + ["--epochs", "2", "--out", b]), log=quiet)
    return abs(straight["history"][-1]["val"]["player/all"]["ADE@4s"] -
               resumed["history"][-1]["val"]["player/all"]["ADE@4s"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None, help="default: all")
    ap.add_argument("--device", default=default_device(), choices=["cuda", "mps", "cpu"])
    ap.add_argument("--out", default=None, help="also write the results as JSON")
    args = ap.parse_args(argv)
    device = args.device
    version = T.ROOT / "VERSION"
    info = {"device": torch.cuda.get_device_name() if device == "cuda" else device, "torch": torch.__version__,
            "python": platform.python_version(), "code": version.read_text() if version.exists() else "git checkout"}
    print(json.dumps(info), flush=True)

    train_set = SoccerWindows(split="train", augment=True)
    small = next(iter(make_loader(train_set, batch_size=16)))
    loader, t = iter(make_loader(train_set, batch_size=64, shuffle=True)), time.perf_counter()
    batches = [next(loader) for _ in range(6)]
    info["loader_s_per_batch"] = load = (time.perf_counter() - t) / len(batches)
    print(f"loader {load:.3f} s/batch (added to every step below)", flush=True)

    rows, failed = {}, []
    print(f"{'model':9s} {'core':5s} {'|d loss|':>9} {'s/step':>7} {'min/epoch':>10} {'vs M2':>6} {'peak GB':>8}")
    for model, core in variants():
        if args.models and model not in args.models:
            continue
        key = f"{model} {core}"
        try:
            r = check(model, core, device, small, batches)
        except (Exception, SystemExit):
            failed.append(key)
            print(f"{model:9s} {core:5s} FAILED\n{traceback.format_exc()}", flush=True)
            continue
        step = r["s_per_step"] + load
        r["speedup_vs_m2"] = (MPS[key] + 0.012) / step if key in MPS else float("nan")
        rows[key] = r
        print(f"{model:9s} {core:5s} {r['diff']:9.1e} {r['s_per_step']:7.3f} {step * 195 / 60:10.2f} "
              f"{r['speedup_vs_m2']:5.1f}x {r['gb']:8.1f}", flush=True)
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()
    gap = check_resume(device)
    info["resume_gap"] = gap
    if not gap < 1e-2:
        failed.append(f"resume (gap {gap:.1e} m)")
    print(f"resume gap {gap:.1e} m\n" + (f"FAILED: {', '.join(failed)}" if failed else f"ALL {len(rows)} PASSED"))
    if args.out:
        Path(args.out).write_text(json.dumps({"info": info, "rows": rows, "failed": failed}, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
