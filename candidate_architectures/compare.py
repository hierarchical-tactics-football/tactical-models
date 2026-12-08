"""Compare runs at a matched epoch: best player-ADE epoch within the first E epochs.

    python3 -m candidate_architectures.compare                                   # runs/cand_*, runs/colab/cand_*, runs/*_full
    python3 -m candidate_architectures.compare runs/b3_s0_long runs/cand_* --epoch 18

Without --epoch, E is the smallest number of epochs any listed run has. A run marked * has fewer
than E epochs (still training, or stopped early), so its row isn't matched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .train import ROOT


def row(history: list, epoch: int) -> dict:
    best = min(history[:epoch], key=lambda h: h["val"]["player/all"]["ADE@4s"])
    v = best["val"]
    return {"best": best["epoch"], "player": v["player/all"]["ADE@4s"], "FDE": v["player/all"]["FDE@4s"],
            "trans": v["player/transition"]["ADE@4s"], "settled": v["player/settled"]["ADE@4s"],
            "ball": v["ball/all"]["ADE@4s"], "ballFDE": v["ball/all"]["FDE@4s"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders")
    ap.add_argument("--epoch", type=int, default=None)
    args = ap.parse_args(argv)
    folders = [Path(r) for r in args.runs] or sorted((ROOT / "runs").glob("**/cand_*")) + sorted((ROOT / "runs").glob("*_full"))
    hist = {f: json.loads((f / "history.json").read_text()) for f in folders if (f / "history.json").exists()}
    if not hist:
        raise SystemExit("no runs with a history.json")
    epoch = args.epoch or min(len(h) for h in hist.values())
    rows = sorted(((row(h, epoch), f, len(h)) for f, h in hist.items()), key=lambda r: r[0]["player"])
    print(f"best player-ADE epoch within the first {epoch} epochs (val, metres)")
    print(f"{'run':28s} {'epochs':>6} {'best':>5} {'player':>7} {'FDE@4':>6} {'trans':>6} {'settl':>6} {'ball':>6} {'bFDE':>6}")
    for r, f, n in rows:
        label = f"{f.parent.name}/{f.name}" if f.parent.name != "runs" else f.name
        print(f"{label:28s} {n:>5}{'*' if n < epoch else ' '} {r['best']:5d} {r['player']:7.3f} {r['FDE']:6.2f} "
              f"{r['trans']:6.2f} {r['settled']:6.2f} {r['ball']:6.2f} {r['ballFDE']:6.2f}")


if __name__ == "__main__":
    main()
