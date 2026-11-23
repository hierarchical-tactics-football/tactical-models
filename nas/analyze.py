"""Search analysis: rung lengths from existing runs, leaderboards, and the winning genome.

    python3 -m nas.analyze fidelity                       # choose --rungs from runs/*_full/history.json
    python3 -m nas.analyze fidelity --glob "runs/*/history.json" --glob "nas/runs/*/c*/history.json"
    python3 -m nas.analyze leaderboard --root nas/runs/A
    python3 -m nas.analyze best --root nas/runs/A         # writes nas/runs/A/best.json (--base for stages B, lstm)

`fidelity` asks: if we stop every run after k epochs, does the ranking by best-so-far fitness
match the ranking after the full run? For each k it prints Spearman's rho over all runs given,
then suggests E1 = the smallest k with rho >= 0.7 and E2 = the smallest with rho >= 0.85.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

from .evaluate import fitness
from .ledger import Ledger, SearchState
from .search import STAGE_CORES, rung_fitness
from .space import DEFAULT, describe


def _f_curve(history: list) -> list[float]:
    """Per-epoch fitness from either history format (htf/train.py or nas/evaluate.py)."""
    out = []
    for row in history:
        if "f" in row:
            out.append(row["f"])
        else:
            val = row["val"]
            out.append(fitness(val["player/all"]["ADE@4s"], val["ball/all"]["ADE@4s"]))
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (as scipy.stats.rankdata)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    for value in np.unique(x):
        tied = x == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(a, b) -> float:
    ra, rb = _ranks(np.asarray(a, float)), _ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def fidelity(patterns: list[str], lo: float = 0.7, hi: float = 0.85, min_epochs: int = 20):
    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    curves = {}
    for p in paths:
        curve = _f_curve(json.loads(Path(p).read_text()))
        if len(curve) >= min_epochs:          # only runs that trained to (or near) convergence
            curves[str(Path(p).parent)] = curve
    print(f"{len(curves)} runs with >= {min_epochs} epochs (of {len(paths)} matched)")
    if len(curves) < 5:
        print("too few runs for a meaningful rank correlation; finish the PR #4 queue first")
        return None
    final = {k: min(c) for k, c in curves.items()}
    longest = max(len(c) for c in curves.values())
    e1 = e2 = None
    print(f"{'k':>3}  {'rho':>5}")
    for k in range(1, longest + 1):
        early = [min(c[:k]) for c in curves.values()]
        rho = spearman(early, list(final.values()))
        print(f"{k:3d}  {rho:5.2f}")
        if e1 is None and rho >= lo:
            e1 = k
        if e2 is None and rho >= hi and (e1 is None or k > e1):
            e2 = k
    if e1 is None or e2 is None:
        print(f"\nno k reaches rho {lo} / {hi}: short runs don't rank these models reliably. "
              "Shrink the search space instead of searching on noise (nas/plan.md §4).")
    else:
        print(f"\nsuggested: --rungs {e1},{e2}")
    return e1, e2


def _state(root: str) -> SearchState:
    events = Ledger(Path(root)).events()
    if not events:
        sys.exit(f"no ledger at {root}/ledger.jsonl")
    return SearchState.replay(events)


def leaderboard(root: str, top: int = 15):
    s = _state(root)
    stage, base = s.config["stage"], s.config.get("base", DEFAULT)
    anchor = s.anchor_id()
    for rung in reversed(range(3)):
        cores = STAGE_CORES[stage][rung]
        rows = [(rung_fitness(s, cid, rung, stage), cid) for cid in s.children]
        rows = sorted(r for r in rows if r[0] is not None)
        if not rows:
            continue
        epochs = s.config["rungs"][rung]
        print(f"\nrung {rung + 1} ({epochs} epochs{', patience' if rung == 2 else ''}): {len(rows)} children")
        print(f"{'id':>4} {'fitness':>8}  " + "  ".join(f"{c + ' p/b':>13}" for c in cores) + f"  {'params':>7}  genome")
        for f, cid in rows[:top]:
            res = [s.results[(cid, rung, c)] for c in cores]
            cells = "  ".join(f"{r['player']:5.2f}/{r['ball']:5.2f}".rjust(13) for r in res)
            params = max(r["params"] for r in res) / 1e3
            mark = " *anchor*" if cid == anchor else ""
            print(f"{cid:4d} {f:8.4f}  {cells}  {params:6.0f}k  {describe(s.children[cid]['genome'], base)}{mark}")


def best(root: str, out: str | None = None):
    s = _state(root)
    stage = s.config["stage"]
    for rung in reversed(range(3)):
        rows = sorted((f, cid) for cid in s.children if (f := rung_fitness(s, cid, rung, stage)) is not None)
        if rows:
            f, cid = rows[0]
            genome = s.children[cid]["genome"]
            path = Path(out or Path(root) / "best.json")
            path.write_text(json.dumps(genome, indent=1))
            note = "" if rung == 2 else f" (only rung {rung + 1} finished: not a final answer)"
            print(f"child {cid}, rung {rung + 1}, fitness {f:.4f}{note} -> {path}")
            return genome
    sys.exit("no results yet")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fidelity")
    f.add_argument("--glob", action="append", default=None, help="history.json pattern (repeatable)")
    f.add_argument("--min-epochs", type=int, default=20)
    lb = sub.add_parser("leaderboard")
    lb.add_argument("--root", required=True)
    lb.add_argument("--top", type=int, default=15)
    b = sub.add_parser("best")
    b.add_argument("--root", required=True)
    b.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "fidelity":
        fidelity(args.glob or ["runs/*_full/history.json"], min_epochs=args.min_epochs)
    elif args.cmd == "leaderboard":
        leaderboard(args.root, args.top)
    else:
        best(args.root, args.out)


if __name__ == "__main__":
    main()
