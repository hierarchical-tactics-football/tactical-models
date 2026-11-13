"""Check htf.metrics against data-pipeline's constant-velocity numbers.

    python3 scripts/check_b2.py            # all DFL matches (the reference set)
    python3 scripts/check_b2.py --split val

Reference (../data-pipeline/plan.md §2): DFL players 0.86 / 2.54 / 7.17 m at 1 / 2 / 4 s and the
ball at 28.9 m at 4 s. Those are point errors at the horizon, so compare them to FDE.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from htf.baselines import constant_velocity  # noqa: E402
from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.metrics import ErrorMeter, format_table  # noqa: E402

REF = {"FDE@1s": 0.86, "FDE@2s": 2.54, "FDE@4s": 7.17}
REF_BALL_4S = 28.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dfl", help="train | val | test | metrica | dfl (train+val+test)")
    args = ap.parse_args()

    if args.split == "dfl":
        splits = SoccerWindows(split="train").meta["splits"]
        ds = SoccerWindows(split=splits["train"] + splits["val"] + splits["test"])
    else:
        ds = SoccerWindows(split=args.split)

    meter = ErrorMeter()
    for batch in make_loader(ds, batch_size=256, shuffle=False):
        meter.update(constant_velocity(batch), batch)
    res = meter.compute()
    print(f"B2 constant velocity on {args.split} ({len(ds)} windows), metres\n")
    print(format_table(res))

    if args.split == "dfl":
        ok = all(abs(res[("player", "all")][k] - v) < 0.02 for k, v in REF.items())
        ok &= abs(res[("ball", "all")]["FDE@4s"] - REF_BALL_4S) < 0.2
        print("\nmatches data-pipeline reference:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
