"""Evaluate trained runs on one split: ADE/FDE at 1-4 s, players and ball, transition and settled.

    HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2 \
      python3 scripts/evaluate.py --split test runs/colab_v2/cand_thrm2_hrm_s{0,1,2}

`test` (and `metrica`) are held out for final numbers: they need --allow-test. Several runs are
summarised as mean ± std of their ADE@4s. --references adds constant and damped velocity.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from candidate_architectures.inputs import DampedVelocity  # noqa: E402
from htf.baselines import constant_velocity  # noqa: E402
from htf.data import DATA_ROOT, SoccerWindows, make_loader  # noqa: E402
from htf.metrics import ErrorMeter, format_table  # noqa: E402
from htf.models import to_device  # noqa: E402
from viz.models import load_run  # noqa: E402


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def evaluate(forecast, loader) -> dict:
    meter = ErrorMeter()
    for batch in loader:
        meter.update(forecast(batch).cpu(), batch)
    return meter.compute()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders with a best.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true", help="allow the held-out test and metrica splits")
    ap.add_argument("--references", action="store_true", help="also constant and damped velocity")
    args = ap.parse_args(argv)
    if args.split in ("test", "metrica") and not args.allow_test:
        raise SystemExit(f"'{args.split}' is held out for final numbers; pass --allow-test")
    loader = list(make_loader(SoccerWindows(split=args.split), batch_size=128))
    print(f"data {DATA_ROOT}, split {args.split}, {sum(len(b['y_fut']) for b in loader)} windows")
    dev = device()
    results = {}
    if args.references:
        dv = DampedVelocity()
        results["constant velocity"] = evaluate(constant_velocity, loader)
        results["damped velocity"] = evaluate(lambda b: b["last_pos"].unsqueeze(1) + dv(b), loader)
    for run in args.runs:
        model = load_run(run, device=dev)
        model = (model[0] if isinstance(model, tuple) else model).eval()
        results[Path(run).name] = evaluate(lambda b: model(to_device(b, dev)), loader)
    for name, res in results.items():
        print(f"\n{name}\n{format_table(res)}")
    if len(args.runs) > 1:
        print("\nmean ± std over runs, ADE@4s")
        for group in [("player", "all"), ("player", "transition"), ("player", "settled"),
                      ("ball", "all"), ("ball", "transition"), ("ball", "settled")]:
            v = np.array([results[Path(r).name][group]["ADE@4s"] for r in args.runs])
            print(f"{'/'.join(group):20s} {v.mean():.3f} ± {v.std(ddof=1):.3f}")


if __name__ == "__main__":
    main()
