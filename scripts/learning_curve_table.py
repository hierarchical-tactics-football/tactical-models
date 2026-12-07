"""Summarize the Step 0 learning curve: best val ADE@4s per number of training matches.

    python3 scripts/learning_curve_table.py
"""

import json
from pathlib import Path

import torch

runs = Path(__file__).resolve().parents[1] / "runs"
print("matches     steps/epoch  best_epoch  epochs_run  player_ADE@4s  ball_ADE@4s  player_FDE@4s")
for k in range(1, 6):
    d = runs / f"lc_b3_k{k}_s0"
    if not (d / "history.json").exists():
        print(f"{k:7d}  (not run)")
        continue
    h = json.loads((d / "history.json").read_text())
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    best = h[ck["epoch"] - 1]["val"]
    log = (runs / f"lc_b3_k{k}_s0.log")
    steps = next((ln.split(", ")[1] for ln in log.read_text().splitlines() if "steps/epoch" in ln), "?") if log.exists() else "?"
    print(f"{k:7d}  {steps:>14s}  {ck['epoch']:10d}  {len(h):10d}  {best['player/all']['ADE@4s']:13.3f}  "
          f"{best['ball/all']['ADE@4s']:11.3f}  {best['player/all']['FDE@4s']:13.3f}")
