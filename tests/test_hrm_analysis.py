"""Checks for the HRM analysis (analysis/).

    python3 tests/test_hrm_analysis.py        (or: pytest tests)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.hrm_analysis import auc, main as analysis_main, ridge_r2  # noqa: E402
from analysis.hrm_trace import Knockout, load_hrm, trace  # noqa: E402
from candidate_architectures.registry import build as build_candidate  # noqa: E402
from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.models import build_model  # noqa: E402
from nas.space import DEFAULT, build as build_nas  # noqa: E402


def _batch(n=6):
    torch.manual_seed(0)
    return next(iter(make_loader(SoccerWindows(split="val"), batch_size=n, shuffle=True)))


def _models():
    torch.manual_seed(0)
    return {"hrm": build_model("hrm"), "hrm+history": build_model("hrm", core_kw={"history": True}),
            "nas resized": build_nas({**DEFAULT, "d_H": 64, "L_blocks": 2, "H_heads": 8, "history": True}, "hrm"),
            "refine": build_candidate("refine")}


def test_trace_reproduces_every_hrm():
    batch = _batch()
    for name, model in _models().items():
        model.eval()
        with torch.no_grad():
            want = model.forward_all(batch)
        out = trace(model, batch)
        assert len(out["forecasts"]) == len(want), name
        for a, b in zip(want, out["forecasts"]):
            assert torch.equal(a, b), name
        assert len(out["z_L"]) == 4 * 8 and len(out["z_H"]) == 4 * 2, name
        assert torch.allclose(out["attn"].sum(-1), torch.ones(()), atol=1e-5), name


def test_knockouts_change_what_they_should():
    batch = _batch()
    model = _models()["hrm+history"].eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))                    # untrained weights are near-symmetric
    full = trace(model, batch)["forecasts"][-1]
    for ko in (Knockout(high="shuffle"), Knockout(high="zero"), Knockout(interaction=False), Knockout(edge_bias=False),
               Knockout(pool=False), Knockout(context=False), Knockout(history=False), Knockout(steps=4),
               Knockout(segments=1)):
        out = trace(model, batch, ko)
        assert not torch.allclose(out["forecasts"][-1], full), ko.label()
    attn = trace(model, batch, Knockout(interaction=False))["attn"]             # (B, heads, N, N)
    eye = torch.eye(23, dtype=torch.bool)
    tracked = batch["mask_obs"].any(1)                                          # untracked rows are unused
    off_diagonal = attn.masked_fill(eye, 0).sum(-1)                             # (B, heads, N)
    assert off_diagonal.permute(0, 2, 1)[tracked].max() < 1e-6                 # only self-attention left
    assert len(trace(model, batch, Knockout(segments=2))["forecasts"]) == 2


def test_probe_math():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 10))
    Y = X @ rng.normal(size=(10, 2)) + 0.01 * rng.normal(size=(2000, 2))
    assert ridge_r2(X[:1500], Y[:1500], X[1500:], Y[1500:]) > 0.99
    assert ridge_r2(X[:1500], rng.normal(size=(1500, 2)), X[1500:], rng.normal(size=(500, 2))) < 0.05
    assert auc(np.arange(10.0), np.arange(10) >= 5) == 1.0 and auc(-np.arange(10.0), np.arange(10) >= 5) == 0.0


def test_end_to_end_on_small_checkpoints():
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        for name, core, kw in (("hrm", "hrm", {"history": True}), ("b3", "b3", {})):
            (Path(d) / name).mkdir()
            model = build_model(core, core_kw=kw or None)
            torch.save({"model": model.state_dict(), "epoch": 1, "args": {"core": core, **kw}}, Path(d) / name / "best.pt")
        model, kind = load_hrm(Path(d) / "hrm")
        assert kind == "hrm"
        analysis_main(["--run", str(Path(d) / "hrm"), "--control", str(Path(d) / "b3"), "--quick",
                       "--device", "cpu", "--out", str(Path(d) / "out")])
        report = (Path(d) / "out" / "report.md").read_text()
        assert "## Verdicts" in report and "high=shuffle" in report and (Path(d) / "out" / "figures.png").exists()



def test_temporal_hrm_analysis():
    batch = _batch()
    torch.manual_seed(0)
    model = build_candidate("thrm").eval()
    with torch.no_grad():
        want = model.forward_all(batch)[0]
    out = trace(model, batch)
    assert torch.equal(out["forecasts"][0], want) and model.knockout is None
    assert len(out["z_L"]) == 20 + 19 and len(out["z_H"]) == 4 + 3            # every frame; every second
    try:
        trace(model, batch, Knockout(segments=1))
    except ValueError:
        pass
    else:
        raise AssertionError("segment knockouts don't apply to the temporal HRM")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "thrm").mkdir()
        torch.save({"model": model.state_dict(), "epoch": 1, "args": {"model": "thrm", "core": "hrm"}},
                   Path(d) / "thrm" / "best.pt")
        assert load_hrm(Path(d) / "thrm")[1] == "temporal"
        analysis_main(["--run", str(Path(d) / "thrm"), "--quick", "--device", "cpu", "--out", str(Path(d) / "out")])
        assert "## Verdicts" in (Path(d) / "out" / "report.md").read_text()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name, flush=True)
