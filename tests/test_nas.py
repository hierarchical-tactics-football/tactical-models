"""Checks for the architecture search (nas/): resized modules, search space, scheduler, resume.

    python3 tests/test_nas.py        (or: pytest tests)

No real training: the scheduler runs with a fake trainer, and the resume check takes two
optimizer steps on 64 windows on CPU.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.models import build_model  # noqa: E402
from htf.models.cores import HRMCore, LSTMCore  # noqa: E402
from htf.models.decoder import Decoder  # noqa: E402
from nas import search as nas_search  # noqa: E402
from nas.evaluate import make_loaders, train_trial  # noqa: E402
from nas.ledger import Ledger, SearchState  # noqa: E402
from nas.resized_hrm import ResizedHRMCore  # noqa: E402
from nas.resized_modules import DeepDecoder, ResizedLSTMCore  # noqa: E402
from nas.space import DEFAULT, STAGES, build, genome_hash, mutate, stratified  # noqa: E402

PER_AGENT = {"x_obs": 2, "mask_obs": 2, "obs_pos": 2, "y_fut": 2, "mask_fut": 2,
             "last_pos": 1, "agent_type": 1, "team": 1, "role": 1}

GENOMES = {   # non-default genomes, name -> (overrides, core)
    "hrm wide H, deep L": ({"d_H": 256, "L_blocks": 2, "H_heads": 8, "L_expansion": 4.0, "history": True}, "hrm"),
    "hrm narrow H, d=96": ({"d": 96, "d_H": 64, "H_blocks": 2, "L_heads": 8, "H_heads": 2, "n_cycles": 1,
                            "t_steps": 2, "n_segments": 2, "one_step_grad": True}, "hrm"),
    "lstm hidden 192": ({"lstm_hidden": 192, "lstm_layers": 3}, "lstm"),
    "b3 all encoder options": ({"gat_layers": 3, "d_pair": 32, "temporal_read": True, "context": True,
                                "dec_hidden": 256, "dec_depth": 3, "d": 192}, "b3"),
}


def _batch(n=8):
    torch.manual_seed(0)
    return next(iter(make_loader(SoccerWindows(split="val"), batch_size=n, shuffle=True)))


def _model(overrides, core):
    torch.manual_seed(0)
    return build({**DEFAULT, **overrides}, core).eval()


def test_resized_defaults_match_originals():
    batch = _batch()
    x = torch.randn(8, 23, 128) * batch["mask_obs"].any(1).unsqueeze(-1)
    for history in (False, True):
        old, new = HRMCore(history=history), ResizedHRMCore(history=history)
        new.load_state_dict(ResizedHRMCore.from_hrm_state_dict(old.state_dict()))
        for mode in ("train", "eval"):
            getattr(old, mode)(), getattr(new, mode)()
            for a, b in zip(old(x, batch), new(x, batch)):
                assert torch.equal(a, b)
    old, new = LSTMCore(), ResizedLSTMCore()
    new.load_state_dict(old.state_dict())
    assert torch.equal(old(x, batch), new(x, batch))
    old, new = Decoder(), DeepDecoder()
    new.load_state_dict(old.state_dict())
    assert torch.equal(old(x), new(x))
    for core in ("b3", "lstm", "hrm"):       # same size as the models trained so far
        n_new = sum(p.numel() for p in build(DEFAULT, core).parameters())
        assert n_new == sum(p.numel() for p in build_model(core).parameters()), core


def test_genomes_shapes_equivariance_masking():
    for name, (overrides, core) in GENOMES.items():
        batch, model = _batch(), _model(overrides, core)
        with torch.no_grad():
            pred = model(batch)
        assert pred.shape == batch["y_fut"].shape and torch.isfinite(pred).all(), name

        perm = torch.randperm(23)
        shuffled = {k: v.index_select(PER_AGENT[k], perm) if k in PER_AGENT else v for k, v in batch.items()}
        with torch.no_grad():
            b = model(shuffled)
        assert torch.allclose(pred[:, :, perm], b, atol=1e-4), name

        hidden = dict(batch)
        hidden["mask_obs"] = batch["mask_obs"].clone()
        hidden["mask_obs"][:, :, 3] = False
        noisy = dict(hidden)
        noisy["x_obs"], noisy["obs_pos"] = batch["x_obs"].clone(), batch["obs_pos"].clone()
        noisy["x_obs"][:, :, 3] += 5.0
        noisy["obs_pos"][:, :, 3] += 20.0
        with torch.no_grad():
            a, b = model(hidden), model(noisy)
        keep = torch.arange(23) != 3
        assert torch.allclose(a[:, :, keep], b[:, :, keep], atol=1e-5), name


def test_space():
    rng = random.Random(0)
    for stage, knobs in STAGES.items():
        pop = stratified(stage, 9, rng)
        for knob, values in knobs.items():
            assert {g[knob] for g in pop} == set(values) or len(values) > 9, (stage, knob)
        for _ in range(50):
            child = mutate(pop[0], stage, rng)
            changed = [k for k in child if child[k] != pop[0][k]]
            assert len(changed) == 1 and changed[0] in knobs, changed
    g = dict(DEFAULT)
    assert genome_hash(g) == genome_hash(json.loads(json.dumps(g)))   # stable through the ledger


def _search(root, children=20, crash_after=None):
    ns = argparse.Namespace(
        stage="A", rungs="3,6", root=str(root), base=None, children=children, population=6, tournament=3,
        promote_frac=1 / 3, full_epochs=10, patience=8, param_cap=1.5e6, seed=0, budget_hours=None,
        device="cpu", dry_run=False, max_steps=None, limit_train=None, limit_val=None)
    s = nas_search.Search(ns)
    calls = {"n": 0}

    def fake_train(state, cid, rung, core):
        if crash_after is not None and calls["n"] >= crash_after:
            raise KeyboardInterrupt
        calls["n"] += 1
        h = int(state.children[cid]["hash"][:6], 16) / 16**6           # fixed "quality" per genome
        f = 1.0 + 0.1 * h - 0.01 * rung + (0.005 if core == "lstm" else 0)
        s.ledger.append({"event": "result", "id": cid, "rung": rung, "core": core, "f": f,
                         "player": 1.85 * f, "ball": 7.9 * f, "best_epoch": 1, "epochs": s.rungs[rung],
                         "status": "done", "params": 1, "s_per_epoch": 1.0})
        return True

    s.train = fake_train
    s.log = lambda msg: None
    try:
        s.run()
    except KeyboardInterrupt:
        pass
    return SearchState.replay(Ledger(root).events())


def test_search_schedule_and_resume():
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        full = _search(Path(a))
        assert len(full.children) == 20
        anchor = full.anchor_id()
        assert anchor == 0 and (0, 1) in full.promoted and (0, 2) in full.promoted
        for (cid, rung) in full.promoted:                       # every promoted trial finished
            for core in nas_search.STAGE_CORES["A"][rung]:
                assert (cid, rung, core) in full.results
        assert len(full.alive()) == 6                            # aging keeps the population size
        n2 = len({c for c, r in full.promoted if r == 2})
        assert 1 <= n2 < len({c for c, r in full.promoted if r == 1}) < 20

        _search(Path(b), crash_after=7)                          # crash, then resume twice
        _search(Path(b), crash_after=25)
        resumed = _search(Path(b))
        assert {i: c["hash"] for i, c in full.children.items()} == {i: c["hash"] for i, c in resumed.children.items()}
        assert full.promoted == resumed.promoted
        assert set(full.results) == set(resumed.results)


def test_trial_resume_is_exact():
    loaders = make_loaders(batch_size=16, limit_train=64, limit_val=64)
    genome = {**DEFAULT, "lr_schedule": "cosine", "dropout": 0.1}
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        quiet = lambda msg: None  # noqa: E731
        straight = train_trial(genome, "b3", 2, Path(a), loaders, seed=5, device="cpu", max_steps=2, log=quiet)
        train_trial(genome, "b3", 1, Path(b), loaders, seed=5, device="cpu", max_steps=2, log=quiet)
        resumed = train_trial(genome, "b3", 2, Path(b), loaders, seed=5, device="cpu", max_steps=2, log=quiet)
        assert [h["f"] for h in straight["history"]] == [h["f"] for h in resumed["history"]]
        wa = torch.load(Path(a) / "last.pt")["model"]
        wb = torch.load(Path(b) / "last.pt")["model"]
        assert all(torch.equal(wa[k], wb[k]) for k in wa)
        assert train_trial(genome, "b3", 2, Path(b), loaders, seed=5, device="cpu", max_steps=2,
                           log=quiet)["epoch"] == 2                 # already there: no more training


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
