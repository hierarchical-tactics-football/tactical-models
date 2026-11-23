"""Search space: genomes, sampling, mutation, and building a model from a genome.

A genome is a plain dict of knob -> value, covering every knob of every stage. `DEFAULT` is
today's model (B3 / LSTM / HRM as trained in findings.md). Each stage searches only its own
knobs; the rest come from a base genome (DEFAULT, or the Stage A winner for stages B and lstm).

    g = sample("A", rng, base=DEFAULT)
    child = mutate(g, "A", rng)
    model = build(child, core="hrm")      # a Forecaster
"""

from __future__ import annotations

import hashlib
import json
import random

from htf.models import Forecaster
from htf.models.cores import IdentityCore
from htf.models.encoder import GraphEncoder

from .resized_hrm import ResizedHRMCore
from .resized_modules import DeepDecoder, ResizedLSTMCore

# knob -> ordered values. Order matters: a "step" mutation moves to a neighbouring value.
SHARED = {
    "d": [96, 128, 192],
    "gat_layers": [1, 2, 3],
    "d_pair": [32, 64, 128],
    "dropout": [0.0, 0.1],
    "temporal_read": [False, True],
    "context": [False, True],
    "dec_hidden": [128, 256],
    "dec_depth": [2, 3],
    "lr": [1e-4, 2e-4, 3e-4, 5e-4, 1e-3],
    "weight_decay": [0.0, 0.01, 0.05],
    "lr_schedule": ["none", "cosine"],
}
HRM = {
    "d_H": [64, 128, 256],
    "L_blocks": [1, 2, 3],
    "H_blocks": [1, 2, 3],
    "L_heads": [2, 4, 8],
    "H_heads": [2, 4, 8],
    "L_expansion": [2.0, 8 / 3, 4.0],
    "H_expansion": [2.0, 8 / 3, 4.0],
    "n_cycles": [1, 2, 3],
    "t_steps": [2, 4, 6],
    "n_segments": [1, 2, 4],
    "one_step_grad": [False, True],
    "history": [False, True],
}
LSTM = {
    "lstm_layers": [1, 2, 3],
    "lstm_hidden": [128, 192, 256],
}
STAGES = {"A": SHARED, "B": HRM, "lstm": LSTM}

DEFAULT = {
    "d": 128, "gat_layers": 2, "d_pair": 64, "dropout": 0.0, "temporal_read": False, "context": False,
    "dec_hidden": 128, "dec_depth": 2, "lr": 3e-4, "weight_decay": 0.01, "lr_schedule": "none",
    "d_H": 128, "L_blocks": 1, "H_blocks": 1, "L_heads": 4, "H_heads": 4,
    "L_expansion": 8 / 3, "H_expansion": 8 / 3, "n_cycles": 2, "t_steps": 4, "n_segments": 4,
    "one_step_grad": False, "history": False,
    "lstm_layers": 2, "lstm_hidden": 128,
}
TRAIN_KNOBS = ("lr", "weight_decay", "lr_schedule")


def genome_hash(genome: dict) -> str:
    """Stable 12-character id of a genome (sorted JSON, floats rounded)."""
    norm = {k: round(v, 6) if isinstance(v, float) else v for k, v in sorted(genome.items())}
    return hashlib.sha1(json.dumps(norm, sort_keys=True).encode()).hexdigest()[:12]


def _with_base(base: dict | None) -> dict:
    out = dict(DEFAULT)
    out.update(base or {})
    unknown = set(out) - set(DEFAULT)
    if unknown:
        raise ValueError(f"unknown knobs: {sorted(unknown)}")
    return out


def sample(stage: str, rng: random.Random, base: dict | None = None) -> dict:
    """Base genome with every knob of `stage` drawn uniformly."""
    g = _with_base(base)
    for knob, values in STAGES[stage].items():
        g[knob] = rng.choice(values)
    return g


def stratified(stage: str, n: int, rng: random.Random, base: dict | None = None) -> list[dict]:
    """n genomes where each knob's values appear as evenly as possible (Latin-hypercube style)."""
    columns = {}
    for knob, values in STAGES[stage].items():
        col = [values[i % len(values)] for i in range(n)]
        rng.shuffle(col)
        columns[knob] = col
    out = []
    for i in range(n):
        g = _with_base(base)
        g.update({knob: col[i] for knob, col in columns.items()})
        out.append(g)
    return out


def mutate(genome: dict, stage: str, rng: random.Random, p_step: float = 0.8) -> dict:
    """Change exactly one knob of `stage`: a step to a neighbouring value (p_step) or a re-sample."""
    child = dict(genome)
    knob = rng.choice(sorted(STAGES[stage]))
    values = STAGES[stage][knob]
    i = _index(values, genome[knob])
    if rng.random() < p_step:
        options = [j for j in (i - 1, i + 1) if 0 <= j < len(values)]
    else:
        options = [j for j in range(len(values)) if j != i]
    child[knob] = values[rng.choice(options)]
    return child


def _index(values: list, value) -> int:
    for i, v in enumerate(values):
        if v == value or (isinstance(v, float) and isinstance(value, float) and abs(v - value) < 1e-9):
            return i
    raise ValueError(f"{value!r} is not one of {values}")


def valid(genome: dict, core: str) -> str | None:
    """None if the genome can be built for `core`, else the reason it can't."""
    if core == "hrm":
        if genome["d"] % genome["L_heads"]:
            return f"d={genome['d']} not divisible by L_heads={genome['L_heads']}"
        if genome["d_H"] % genome["H_heads"]:
            return f"d_H={genome['d_H']} not divisible by H_heads={genome['H_heads']}"
    return None


def build(genome: dict, core: str) -> Forecaster:
    """Forecaster for one core ("b3" | "lstm" | "hrm") from a genome."""
    g = genome
    encoder = GraphEncoder(d=g["d"], n_layers=g["gat_layers"], d_pair=g["d_pair"], dropout=g["dropout"],
                           temporal_read=g["temporal_read"], context=g["context"])
    if core == "b3":
        core_module = IdentityCore(g["d"])
    elif core == "lstm":
        core_module = ResizedLSTMCore(g["d"], hidden=g["lstm_hidden"], n_layers=g["lstm_layers"])
    elif core == "hrm":
        core_module = ResizedHRMCore(
            g["d"], d_H=g["d_H"], L_blocks=g["L_blocks"], H_blocks=g["H_blocks"],
            L_heads=g["L_heads"], H_heads=g["H_heads"], L_expansion=g["L_expansion"],
            H_expansion=g["H_expansion"], n_cycles=g["n_cycles"], t_steps=g["t_steps"],
            n_segments=g["n_segments"], one_step_grad=g["one_step_grad"], history=g["history"])
    else:
        raise ValueError(f"unknown core {core!r}")
    decoder = DeepDecoder(core_module.d_out, d_hidden=g["dec_hidden"], depth=g["dec_depth"])
    return Forecaster(encoder, core_module, decoder)


def n_params(genome: dict, core: str) -> int:
    return sum(p.numel() for p in build(genome, core).parameters())


def describe(genome: dict, reference: dict | None = None) -> str:
    """Knobs that differ from `reference` (default DEFAULT), e.g. 'd=192 L_blocks=2'."""
    ref = reference or DEFAULT
    diff = [f"{k}={_fmt(v)}" for k, v in genome.items() if v != ref.get(k)]
    return " ".join(diff) or "(default)"


def _fmt(v):
    return f"{v:.3g}" if isinstance(v, float) else str(v)
