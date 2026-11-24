"""Aging evolution with successive-halving rungs (see nas/plan.md, §4).

    python3 -m nas.search --stage A --rungs 15,30                    # start, or resume (same command)
    python3 -m nas.search --stage B --rungs 15,30 --base nas/runs/A/best.json
    python3 -m nas.search --stage lstm --rungs 15,30 --base nas/runs/A/best.json
    python3 -m nas.search --stage A --rungs 15,30 --dry-run          # initial population, no training
    python3 -m nas.search --stage A --rungs 15,30 --budget-hours 8   # stop cleanly after ~8 h

Run `python3 -m nas.analyze fidelity` first to choose --rungs (E1, E2) from existing runs.
Re-running the same command resumes from `<root>/ledger.jsonl` and each trial's `last.pt`;
a run that is killed loses at most one epoch. `--children` may be raised on resume to extend a
search; the other settings must match the ledger.

How it works:
- Child 0 is the *anchor*: the base genome unchanged (today's model in Stage A). It is always
  promoted, so every rung has a reference. Children 1..P-1 are a stratified random sample.
- Afterwards each new child mutates one knob of the best of S random population members (by
  rung-1 fitness), and the oldest member is retired (aging evolution).
- Every child trains to rung 1 (E1 epochs). A child whose rung-r fitness ranks in the top
  `promote_frac` of all rung-r results is promoted to rung r+1 (asynchronous successive
  halving). The last rung is the full schedule (60 epochs, patience 8).
- Fitness (lower is better): Stage A = mean over cores of f + the worst regression of any core
  against the anchor at the same rung; stages B and lstm = the single core's f.
- Pending work always runs first (unfinished trials, then promotions, then new children).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

from .evaluate import FULL_EPOCHS, best_so_far, default_device, make_loaders, train_trial
from .ledger import Ledger, SearchState
from .space import DEFAULT, describe, genome_hash, mutate, n_params, sample, stratified, valid

# cores trained at rung 0, 1, 2 for each stage
STAGE_CORES = {
    "A": (("b3", "hrm"), ("b3", "hrm"), ("b3", "hrm", "lstm")),
    "B": (("hrm",),) * 3,
    "lstm": (("lstm",),) * 3,
}
MATCHED = ("stage", "rungs", "full_epochs", "patience", "population", "tournament", "promote_frac",
           "seed", "param_cap", "base_hash", "max_steps", "limit_train", "limit_val")


def trial_seed(genome_hash_: str, core: str, search_seed: int) -> int:
    return int(hashlib.sha1(f"{genome_hash_}-{core}-{search_seed}".encode()).hexdigest()[:8], 16) % 2**31


def rung_fitness(state: SearchState, cid: int, rung: int, stage: str) -> float | None:
    """Fitness of child `cid` at `rung`, or None until all of that rung's cores have a result."""
    cores = STAGE_CORES[stage][rung]
    rows = [state.results.get((cid, rung, c)) for c in cores]
    if any(r is None for r in rows):
        return None
    fs = {c: r["f"] for c, r in zip(cores, rows)}
    if len(cores) == 1:
        return fs[cores[0]]
    anchor = state.anchor_id()
    penalty = 0.0
    if anchor is not None and anchor != cid:
        ref = {c: state.results.get((anchor, rung, c)) for c in cores}
        if all(ref.values()):
            penalty = max(0.0, max(fs[c] - ref[c]["f"] for c in cores))
    return sum(fs.values()) / len(fs) + penalty


class Search:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.root or f"nas/runs/{args.stage}")
        self.ledger = Ledger(self.root)
        self.rungs = [int(x) for x in args.rungs.split(",")] + [args.full_epochs]
        if len(self.rungs) != 3 or not self.rungs[0] < self.rungs[1] < self.rungs[2]:
            raise SystemExit(f"--rungs must be two increasing epoch counts below {args.full_epochs}")
        self.base = dict(DEFAULT)
        if args.base:
            self.base.update(json.loads(Path(args.base).read_text()))
        self.stage = args.stage
        self.deadline = time.time() + args.budget_hours * 3600 if args.budget_hours else None
        self.loaders = None
        self.log_path = self.root / "search.log"

    # ---------------------------------------------------------------- bookkeeping
    def log(self, msg: str):
        print(msg, flush=True)
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as fh:
            fh.write(msg + "\n")

    def config(self) -> dict:
        a = self.args
        return {"stage": a.stage, "rungs": self.rungs, "full_epochs": a.full_epochs, "patience": a.patience,
                "population": a.population, "tournament": a.tournament, "promote_frac": a.promote_frac,
                "seed": a.seed, "param_cap": a.param_cap, "base_hash": genome_hash(self.base),
                "base": self.base, "children": a.children, "max_steps": a.max_steps,
                "limit_train": a.limit_train, "limit_val": a.limit_val}

    def check_config(self, state: SearchState):
        new = self.config()
        if state.config is None:
            self.ledger.append({"event": "config", **new})
            return
        diff = [k for k in MATCHED if state.config.get(k) != new[k]]
        if diff:
            raise SystemExit(f"settings differ from the ledger in {self.ledger.path}: "
                             + ", ".join(f"{k} (ledger {state.config.get(k)!r}, now {new[k]!r})" for k in diff)
                             + ". Use the original settings to resume, or a new --root.")

    def admissible(self, genome: dict, state: SearchState) -> bool:
        cores = STAGE_CORES[self.stage][-1]
        if genome_hash(genome) in state.hashes:
            return False
        if any(valid(genome, c) for c in cores):
            return False
        return max(n_params(genome, c) for c in cores) <= self.args.param_cap

    # ---------------------------------------------------------------- scheduling
    def next_work(self, state: SearchState):
        """('train', id, rung, core) | ('promote', id, rung) | ('child', genome, parent, kind) | None."""
        # 1. unfinished trials, oldest first
        for cid in sorted(state.children):
            for rung in range(state.max_rung(cid) + 1):
                for core in STAGE_CORES[self.stage][rung]:
                    if (cid, rung, core) not in state.results:
                        return ("train", cid, rung, core)
        # 2. promotions, top rung first
        anchor = state.anchor_id()
        for rung in reversed(range(len(self.rungs) - 1)):
            scored = [(rung_fitness(state, cid, rung, self.stage), cid) for cid in sorted(state.children)]
            scored = sorted((f, cid) for f, cid in scored if f is not None)
            quota = math.floor(len(scored) * self.args.promote_frac)
            top = {cid for _, cid in scored[:quota]} | ({anchor} if anchor in {c for _, c in scored} else set())
            for _, cid in scored:
                if cid in top and (cid, rung + 1) not in state.promoted:
                    return ("promote", cid, rung + 1)
        # 3. new children
        if len(state.children) >= self.args.children:
            return None
        child = self.new_child(state)
        return None if child is None else ("child", *child)

    def new_child(self, state: SearchState):
        """(genome, parent, kind) for the next child: anchor, then initial population, then mutants.

        None when no new admissible genome can be found (a small space, such as stage lstm's 9
        genomes, is then fully covered and the search ends)."""
        n = len(state.children)
        if n == 0:
            return dict(self.base), None, "anchor"
        if n < self.args.population:
            pool = stratified(self.stage, self.args.population - 1, random.Random(f"{self.args.seed}-init"), self.base)
            for g in pool[n - 1:]:
                if self.admissible(g, state):
                    return g, None, "init"
            fallback = random.Random(f"{self.args.seed}-init-{n}")
            for _ in range(200):
                g = sample(self.stage, fallback, self.base)
                if self.admissible(g, state):
                    return g, None, "init"
            return None
        rng = random.Random(f"{self.args.seed}-child-{n}")
        members = [(rung_fitness(state, cid, 0, self.stage), cid) for cid in state.alive()]
        members = [m for m in members if m[0] is not None]
        for _ in range(200):
            entrants = rng.sample(members, min(self.args.tournament, len(members)))
            parent = min(entrants)[1]
            child = mutate(state.children[parent]["genome"], self.stage, rng)
            if self.admissible(child, state):
                return child, parent, "mutant"
        return None   # 200 mutations in a row were duplicates or over --param-cap

    # ---------------------------------------------------------------- actions
    def add_child(self, state: SearchState, genome: dict, parent, kind: str):
        cid = len(state.children)
        self.ledger.append({"event": "child", "id": cid, "genome": genome, "hash": genome_hash(genome),
                            "parent": parent, "kind": kind})
        self.log(f"child {cid} ({kind}{'' if parent is None else f' of {parent}'}): "
                 f"{describe(genome, self.base)}")
        alive = state.alive() + [cid]
        if len(alive) > self.args.population:
            self.ledger.append({"event": "retire", "id": alive[0]})

    def train(self, state: SearchState, cid: int, rung: int, core: str) -> bool:
        """Train one trial to the end of `rung`. False if the time budget paused it."""
        if self.loaders is None:
            self.loaders = make_loaders(limit_train=self.args.limit_train, limit_val=self.args.limit_val)
        child = state.children[cid]
        last = rung == len(self.rungs) - 1
        self.log(f"train child {cid} {core} to epoch {self.rungs[rung]} (rung {rung + 1}/{len(self.rungs)})")
        res = train_trial(child["genome"], core, self.rungs[rung], self.root / f"c{cid:04d}_{core}",
                          self.loaders, trial_seed(child["hash"], core, self.args.seed), device=self.args.device,
                          patience=self.args.patience if last else None, deadline=self.deadline,
                          max_steps=self.args.max_steps, log=self.log)
        if res["status"] == "paused":
            return False
        best = best_so_far(res["history"], self.rungs[rung])
        self.ledger.append({"event": "result", "id": cid, "rung": rung, "core": core, "f": best["f"],
                            "player": best["player_all_ADE@4s"], "ball": best["ball_all_ADE@4s"],
                            "best_epoch": best["epoch"], "epochs": res["epoch"], "status": res["status"],
                            "params": res["params"], "s_per_epoch": res["s_per_epoch"]})
        return True

    def run(self):
        state = SearchState.replay(self.ledger.events())
        self.check_config(state)
        self.log(f"search {self.stage} in {self.root}: {len(state.children)} children so far, "
                 f"rungs {self.rungs}, device {self.args.device}")
        while True:
            if self.deadline is not None and time.time() > self.deadline:
                self.log("time budget reached; run the same command to resume")
                return
            state = SearchState.replay(self.ledger.events())
            work = self.next_work(state)
            if work is None:
                self.log("search finished; see `python3 -m nas.analyze leaderboard --root " + str(self.root) + "`")
                return
            if work[0] == "child":
                self.add_child(state, *work[1:])
            elif work[0] == "promote":
                self.ledger.append({"event": "promote", "id": work[1], "rung": work[2]})
                self.log(f"promote child {work[1]} to rung {work[2] + 1}")
            elif not self.train(state, *work[1:]):
                self.log("time budget reached mid-trial; run the same command to resume")
                return

    def dry_run(self):
        """Print the anchor and initial population with parameter counts; no training, no ledger."""
        state = SearchState()
        cores = STAGE_CORES[self.stage][-1]
        for i in range(self.args.population):
            child = self.new_child(state)
            if child is None:
                print(f"space exhausted after {i} genomes")
                break
            genome, _, kind = child
            state.children[i] = {"id": i, "genome": genome, "hash": genome_hash(genome), "kind": kind}
            state.hashes.add(genome_hash(genome))
            params = ", ".join(f"{c} {n_params(genome, c) / 1e3:.0f}k" for c in cores)
            print(f"{i:3d} {kind:6s} [{params}]  {describe(genome, self.base)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=sorted(STAGE_CORES))
    ap.add_argument("--rungs", required=True, help="E1,E2: epochs for rungs 1 and 2 (from `nas.analyze fidelity`)")
    ap.add_argument("--root", default=None, help="ledger and checkpoints (default nas/runs/<stage>); a Drive folder on Colab")
    ap.add_argument("--base", default=None, help="JSON genome for the knobs this stage doesn't search")
    ap.add_argument("--children", type=int, default=40, help="total children including the initial population")
    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--tournament", type=int, default=4)
    ap.add_argument("--promote-frac", type=float, default=1 / 3)
    ap.add_argument("--full-epochs", type=int, default=FULL_EPOCHS)
    ap.add_argument("--patience", type=int, default=8, help="early stopping, last rung only")
    ap.add_argument("--param-cap", type=float, default=1.5e6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-hours", type=float, default=None)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dry-run", action="store_true", help="print the initial population; no training")
    ap.add_argument("--max-steps", type=int, default=None, help=argparse.SUPPRESS)    # smoke tests
    ap.add_argument("--limit-train", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--limit-val", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    search = Search(args)
    search.dry_run() if args.dry_run else search.run()


if __name__ == "__main__":
    sys.exit(main())
