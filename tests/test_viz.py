"""Checks for the forecast visualizer (viz/).

    python3 tests/test_viz.py        (or: pytest tests)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from htf.data import SoccerWindows  # noqa: E402
from htf.models import build_model  # noqa: E402
from viz import run as viz_run  # noqa: E402
from viz.forecast_viz import ForecastViz, to_numpy, window_errors  # noqa: E402
from viz.models import as_batch, constant_velocity_forecast, forecast, load_run  # noqa: E402

_VAL = None


def _item(i=100):
    global _VAL
    _VAL = _VAL or SoccerWindows(split="val")
    return _VAL[i]


def test_frames_errors_and_hidden_agents():
    item = to_numpy(_item())
    item["mask_obs"][:, 3] = False                    # agent 3 never tracked: must never be drawn
    item["mask_fut"][:, 3] = False
    truth = item["y_fut"].copy()
    viz = ForecastViz(item, {"perfect": truth, "shifted": truth + [3.0, 4.0]})
    assert len(viz.frames) == 40 and viz.frames[19].step == 0 and viz.frames[20].step == 1
    assert viz.errors["perfect"]["player"] == 0 and abs(viz.errors["shifted"]["ball"] - 5.0) < 1e-6
    assert not viz.seen()[3]
    for frame in viz.frames:
        pos, visible = viz.state(frame)
        assert not visible[3]
        segs, _ = viz.edges(pos, visible)
        assert not np.any(np.all(np.isclose(segs, pos[3]), axis=-1))    # no edge touches agent 3
    lo, hi = viz.bounds[:, 0], viz.bounds[:, 1]
    assert np.all(hi > lo)


def test_renders_gif_and_png():
    item = _item()
    cv = constant_velocity_forecast(item)
    for zoom in (False, True):
        viz = ForecastViz(item, {"B2": cv}, title="test", zoom=zoom)
        with tempfile.TemporaryDirectory() as d:
            gif, png = Path(d) / "a.gif", Path(d) / "a.png"
            viz.save(gif, dpi=40)
            viz.summary(png)
            from PIL import Image
            assert Image.open(gif).n_frames == 40 and png.stat().st_size > 10_000


def test_load_run_matches_the_model():
    item = _item()
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        model = build_model("hrm", core_kw={"history": True}).eval()
        (Path(d) / "htf").mkdir()
        torch.save({"model": model.state_dict(), "epoch": 3, "args": {"core": "hrm", "history": True}},
                   Path(d) / "htf" / "best.pt")
        loaded, label = load_run(Path(d) / "htf")
        assert label == "hrm + history, epoch 3"
        with torch.no_grad():
            want = model(as_batch(item))[0].numpy()
        assert np.allclose(forecast(loaded, item), want, atol=1e-6)
        try:
            from candidate_architectures.registry import build
        except ImportError:
            return
        torch.manual_seed(0)
        cand = build("kin", "b3").eval()
        (Path(d) / "cand").mkdir()
        torch.save({"model": cand.state_dict(), "epoch": 5, "args": {"model": "kin", "core": "b3"}},
                   Path(d) / "cand" / "best.pt")
        loaded, label = load_run(Path(d) / "cand")
        assert label == "kin (b3), epoch 5"
        with torch.no_grad():
            assert np.allclose(forecast(loaded, item), cand(as_batch(item))[0].numpy(), atol=1e-6)


def test_cli_guards_and_picks():
    try:
        viz_run.main(["--split", "test"])
    except SystemExit as err:
        assert err.code == 2
    else:
        raise AssertionError("the test split must need --allow-test")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.png"
        viz_run.main(["--pick", "settled", "--seed", "1", "--b2", "--format", "png", "--out", str(out)])
        assert out.exists()
    item = to_numpy(_item())
    assert window_errors(item["y_fut"], item) == {"player": 0.0, "ball": 0.0}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name, flush=True)
