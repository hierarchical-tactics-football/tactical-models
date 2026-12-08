"""Render one window with the forecasts of one or more trained models.

    python3 -m viz.run --run runs/cand_kin_b3_s0 --index 812
    python3 -m viz.run --run runs/b3_s0_long --run runs/cand_kin_b3_s0 --pick transition --seed 3
    python3 -m viz.run --run runs/cand_kin_b3_s0 --pick worst --what ball --b2 --zoom
    python3 -m viz.run --run runs/cand_kin_b3_s0 --index 812 --format png      # one still image

Writes viz/output/<name>.gif (or .mp4 / .png) and prints the window's errors per model.
Add --b2 to also draw constant velocity (B2), and --zoom to crop to where the agents are.

Picking a window (`val` by default; `test` and `metrica` need --allow-test, as they are kept for
final numbers): --index N, or --pick transition | settled | random (with --seed), or
--pick worst | best | median by the first model's error on --what (player | ball), which runs that
model over the whole split.

Use the data version the runs were trained on: HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2
for data-v2 runs, unset for v1 (every run on this Mac before 2026-12-07).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from htf.data import DATA_ROOT, SoccerWindows, make_loader

from .forecast_viz import ForecastViz, window_errors
from .models import constant_velocity_forecast, forecast, load_run

OUT = Path(__file__).resolve().parent / "output"


def pick_index(ds, args, model) -> int:
    rng = np.random.default_rng(args.seed)
    if args.index is not None:
        if not 0 <= args.index < len(ds):
            raise SystemExit(f"--index must be in 0..{len(ds) - 1} for split {args.split}")
        return args.index
    if args.pick in ("transition", "settled", "random"):
        labels = ds.is_transition()
        pool = np.arange(len(ds)) if args.pick == "random" else np.flatnonzero(labels == (args.pick == "transition"))
        return int(rng.choice(pool))
    if model is None:
        raise SystemExit(f"--pick {args.pick} needs at least one --run")
    errors = []
    for batch in make_loader(ds, batch_size=256):
        pred = forecast(model, batch, args.device)
        items = [{k: v[i].numpy() for k, v in batch.items()} for i in range(len(pred))]
        errors += [window_errors(p, it)[args.what] for p, it in zip(pred, items)]
    errors = np.asarray(errors)
    order = np.argsort(np.where(np.isnan(errors), np.inf, errors))
    valid = order[: int(np.isfinite(errors).sum())]
    return int({"best": valid[0], "worst": valid[-1], "median": valid[len(valid) // 2]}[args.pick])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], help="run folder with best.pt (repeat to compare)")
    ap.add_argument("--label", action="append", default=None, help="legend name per --run, in order")
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true", help="allow the test and metrica splits")
    ap.add_argument("--index", type=int, default=None, help="window index in the split")
    ap.add_argument("--pick", default="transition", choices=["transition", "settled", "random", "worst", "best", "median"])
    ap.add_argument("--what", default="player", choices=["player", "ball"], help="error used by --pick worst/best/median")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--b2", action="store_true", help="also draw the constant-velocity reference (B2)")
    ap.add_argument("--zoom", action="store_true", help="crop to the agents instead of the whole pitch")
    ap.add_argument("--format", default="gif", choices=["gif", "mp4", "png"])
    ap.add_argument("--out", default=None, help="output file (default viz/output/<split>_<index>.<format>)")
    ap.add_argument("--radius", type=float, default=15.0, help="draw graph edges between agents closer than this (m)")
    ap.add_argument("--no-edges", action="store_true")
    ap.add_argument("--fps", type=int, default=5, help="5 = real time")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    if args.split in ("test", "metrica") and not args.allow_test:
        ap.error(f"split {args.split!r} is kept for final numbers; pass --allow-test if you mean it")
    if args.label and len(args.label) != len(args.run):
        ap.error("give one --label per --run")

    meta = json.loads((DATA_ROOT / "meta.json").read_text())
    print(f"data: {DATA_ROOT} (version {meta.get('version', 1)}); split {args.split}", file=sys.stderr)
    models = [load_run(r, args.device) for r in args.run]
    names = args.label or [label for _, label in models]
    role_mode = "gk_only" if args.split == "metrica" else "full"
    ds = SoccerWindows(split=args.split, role_mode=role_mode)
    index = pick_index(ds, args, models[0][0] if models else None)
    item = ds[index]

    forecasts = {name: forecast(m, item, args.device) for (m, _), name in zip(models, names)}
    if args.b2:
        forecasts["constant velocity (B2)"] = constant_velocity_forecast(item)
    match = ds.keys[int(item["match"])]
    title = f"{match}, {args.split} window {index}"
    viz = ForecastViz(item, forecasts, title=title, radius=args.radius, show_edges=not args.no_edges,
                      zoom=args.zoom)

    OUT.mkdir(parents=True, exist_ok=True)
    out = Path(args.out or OUT / f"{args.split}_{index}.{args.format}")
    with torch.no_grad():
        viz.summary(out) if args.format == "png" else viz.save(out, fps=args.fps)
    print(f"{title} ({'transition' if bool(item['is_transition']) else 'settled'})")
    for name, e in viz.errors.items():
        print(f"  {name:40s} ADE@4s players {e['player']:5.2f} m   ball {e['ball']:5.2f} m")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
