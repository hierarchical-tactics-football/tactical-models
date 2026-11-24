"""Append-only search ledger (`<root>/ledger.jsonl`) and the state rebuilt from it.

The ledger is the only search state: every decision is an event, written before it is acted on,
so a search can be killed at any point and resumed by running the same command again.

Events (one JSON object per line, each with "event" and "t"):
    config    the search settings (checked on resume)
    child     id, genome, hash, parent (None for the initial population), kind ("anchor" | "init" | "mutant")
    result    id, rung, core, f, player, ball, epochs, params, s_per_epoch, status
    promote   id, rung (the rung it now trains to)
    retire    id (aged out of the population; its results stay valid)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path


class Ledger:
    def __init__(self, root: Path):
        self.path = Path(root) / "ledger.jsonl"      # the folder is created on the first write

    def events(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:   # a line cut off by a crash mid-write: ignore it
                break
        return out

    def append(self, event: dict) -> dict:
        event = {**event, "t": time.time()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(event) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return event


@dataclass
class SearchState:
    config: dict | None = None
    children: dict = field(default_factory=dict)       # id -> child event
    results: dict = field(default_factory=dict)        # (id, rung, core) -> result event
    promoted: set = field(default_factory=set)         # (id, rung): id trains to that rung (rung >= 1)
    retired: set = field(default_factory=set)
    hashes: set = field(default_factory=set)

    @classmethod
    def replay(cls, events: list[dict]) -> "SearchState":
        s = cls()
        for e in events:
            kind = e["event"]
            if kind == "config":
                s.config = e
            elif kind == "child":
                s.children[e["id"]] = e
                s.hashes.add(e["hash"])
            elif kind == "result":
                s.results[(e["id"], e["rung"], e["core"])] = e
            elif kind == "promote":
                s.promoted.add((e["id"], e["rung"]))
            elif kind == "retire":
                s.retired.add(e["id"])
        return s

    def anchor_id(self) -> int | None:
        return next((i for i, c in self.children.items() if c["kind"] == "anchor"), None)

    def alive(self) -> list[int]:
        """Population members in birth order."""
        return [i for i in sorted(self.children) if i not in self.retired]

    def max_rung(self, cid: int) -> int:
        """Highest rung this child is scheduled to train to."""
        return max([0] + [r for (i, r) in self.promoted if i == cid])
