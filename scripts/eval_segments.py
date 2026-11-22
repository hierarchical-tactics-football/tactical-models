"""Ablation A2, test-time half: evaluate a trained HRM checkpoint with more (or fewer) refinement
segments at test time than it was trained with. Uses `val` only.

    python3 scripts/eval_segments.py runs/hrm_s0_full/best.pt
    python3 scripts/eval_segments.py runs/hrm_m1_s0/best.pt --segments 1 2 4 8

Prints player and ball ADE/FDE@4s for each test-time segment count M_test.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.models import build_model  # noqa: E402
from htf.train import default_device, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--segments", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12])
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    train_args = ckpt["args"]
    if train_args["core"] != "hrm":
        sys.exit("eval_segments.py only applies to HRM checkpoints")
    core_kw = {}
    if train_args.get("segments") is not None:
        core_kw["n_segments"] = train_args["segments"]
    if train_args.get("one_step_grad"):
        core_kw["one_step_grad"] = True
    if train_args.get("history"):
        core_kw["history"] = True
    model = build_model("hrm", core_kw=core_kw).to(args.device)
    model.load_state_dict(ckpt["model"])
    m_train = model.core.n_segments

    val_loader = make_loader(SoccerWindows(split="val"), batch_size=256, shuffle=False)
    print(f"{args.checkpoint}: trained with M = {m_train}, one-step grad = {model.core.one_step_grad}, "
          f"best epoch {ckpt['epoch']}\n")
    print(f"{'M_test':>6}  {'player ADE@4s':>13}  {'player FDE@4s':>13}  {'ball ADE@4s':>11}  {'ball FDE@4s':>11}")
    for m in args.segments:
        model.core.n_segments_eval = m
        val = evaluate(model, val_loader, args.device)
        p, b = val[("player", "all")], val[("ball", "all")]
        tag = "  (= training)" if m == m_train else ""
        print(f"{m:6d}  {p['ADE@4s']:13.2f}  {p['FDE@4s']:13.2f}  {b['ADE@4s']:11.2f}  {b['FDE@4s']:11.2f}{tag}")


if __name__ == "__main__":
    main()
