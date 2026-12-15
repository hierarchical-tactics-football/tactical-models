"""Checks for every candidate architecture and core, and for the training script.

    python3 tests/test_candidate_architectures.py        (or: pytest tests)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from candidate_architectures import train as T  # noqa: E402
from candidate_architectures.inputs import DampedVelocity  # noqa: E402
from candidate_architectures.registry import build, resolve_core, variants  # noqa: E402
from htf.data import SoccerWindows, make_loader  # noqa: E402
from htf.models import build_model, training_loss  # noqa: E402

PER_AGENT = {"x_obs": 2, "mask_obs": 2, "obs_pos": 2, "y_fut": 2, "mask_fut": 2,
             "last_pos": 1, "agent_type": 1, "team": 1, "role": 1}
_VAL = None


def _batch(n=6):
    global _VAL
    _VAL = _VAL or SoccerWindows(split="val")
    torch.manual_seed(0)
    return next(iter(make_loader(_VAL, batch_size=n, shuffle=True)))


def _model(model, core, jitter=True):
    """Eval-mode model. `jitter` moves zero-initialised layers off zero, so checks aren't trivial."""
    torch.manual_seed(0)
    m = build(model, core).eval()
    if jitter:
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.02 * torch.randn_like(p))
    return m


def _hide(batch, agent):
    """The batch with one agent never tracked (zero features, as the loader does)."""
    out = {k: v.clone() for k, v in batch.items()}
    out["mask_obs"][:, :, agent] = False
    out["mask_fut"][:, :, agent] = False
    for key in ("x_obs", "obs_pos"):
        out[key][:, :, agent] = 0
    out["last_pos"][:, agent] = 0
    return out


def test_shapes_and_gradients():
    batch = _batch()
    for model, core in variants():
        m = _model(model, core).train()
        for pred in m.forward_all(batch):
            assert pred.shape == batch["y_fut"].shape and torch.isfinite(pred).all(), (model, core)
        for b in (batch, _hide(batch, 3)):
            m.zero_grad()
            training_loss(m, b).backward()
            for name, p in m.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), (model, core, name)
        fresh = _model(model, core, jitter=False).train()        # zero-initialised layers included
        training_loss(fresh, _hide(batch, 3)).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in fresh.parameters()), (model, core)


def test_agent_order_equivariance():
    batch = _batch()
    perm = torch.randperm(23, generator=torch.Generator().manual_seed(1))
    shuffled = {k: v.index_select(PER_AGENT[k], perm) if k in PER_AGENT else v for k, v in batch.items()}
    for model, core in variants():
        m = _model(model, core)
        with torch.no_grad():
            a, b = m(batch), m(shuffled)
        assert torch.allclose(a[:, :, perm], b, atol=2e-3), (model, core, (a[:, :, perm] - b).abs().max())


def test_missing_agents_are_ignored():
    """Features of an untracked agent, or of an untracked step, must not change other forecasts."""
    batch = _batch()
    keep = torch.arange(23) != 3
    hidden = _hide(batch, 3)
    noisy = {k: v.clone() for k, v in hidden.items()}
    noisy["x_obs"][:, :, 3] += 5.0
    noisy["obs_pos"][:, :, 3] += 20.0
    noisy["last_pos"][:, 3] += 20.0
    partial = {k: v.clone() for k, v in batch.items()}           # agent 5 untracked for steps 4-9
    partial["mask_obs"][:, 4:10, 5] = False
    partial_noisy = {k: v.clone() for k, v in partial.items()}
    partial_noisy["x_obs"][:, 4:10, 5] += 5.0
    partial_noisy["obs_pos"][:, 4:10, 5] += 20.0
    for model, core in variants():
        m = _model(model, core)
        with torch.no_grad():
            a, b = m(hidden), m(noisy)
            assert torch.allclose(a[:, :, keep], b[:, :, keep], atol=1e-3), (model, core, "never tracked")
            assert torch.allclose(m(partial), m(partial_noisy), atol=1e-3), (model, core, "partly tracked")


def test_targets_are_not_read():
    batch = _batch()
    other = {k: v.clone() for k, v in batch.items()}
    other["y_fut"] += 100.0
    other["mask_fut"] = ~other["mask_fut"]
    for model, core in variants():
        m = _model(model, core)
        with torch.no_grad():
            assert torch.equal(m(batch), m(other)), (model, core)


def test_controls_match_originals():
    batch = _batch()
    for name in ("b3", "lstm", "hrm", "hrm_hist"):
        core = resolve_core(name)
        torch.manual_seed(0)
        old = build_model(core, core_kw={"history": True} if name == "hrm_hist" else None).eval()
        torch.manual_seed(0)
        new = build(name).eval()
        with torch.no_grad():
            assert torch.equal(old(batch), new(batch)), name


def test_kin_starts_at_damped_velocity_and_pointer_keeps_players():
    batch = _batch()
    anchor = batch["last_pos"].unsqueeze(1) + DampedVelocity()(batch)
    m = _model("kin", "b3", jitter=False)
    with torch.no_grad():
        assert torch.allclose(m(batch), anchor, atol=1e-4)
        combo = _model("combo", "b3", jitter=False)               # rollout splits the anchor into chunks
        players = batch["agent_type"][0] != 2
        assert torch.allclose(combo(batch)[:, :, players], anchor[:, :, players], atol=1e-3)
        for name in ("thrm2", "thrm2_flat", "tlstm2"):                 # v2 temporal models start there too
            assert torch.allclose(_model(name, None, jitter=False)(batch), anchor, atol=1e-4), name
        p = _model("pointer", "b3")
        z = p.core(p.encoder(batch), batch)
        assert torch.equal(p(batch)[:, :, players], p.head(z, batch)[:, :, players])


def test_each_model_overfits_a_batch():
    batch = _batch(8)
    for model, core in variants():
        torch.manual_seed(0)
        m = build(model, core).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        losses = []
        for _ in range(60):
            loss = training_loss(m, batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        print(f"     {model:9s} {core:5s} {losses[0]:5.2f} -> {losses[-1]:4.2f} m")
        assert losses[-1] < 0.6 * losses[0], (model, core, losses[0], losses[-1])


def test_resume_is_exact_and_settings_are_checked():
    base = ["--model", "kin", "--device", "cpu", "--batch-size", "16", "--max-steps", "2",
            "--limit-train", "64", "--limit-val", "32"]
    quiet = lambda msg: None  # noqa: E731
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        T.train(T.parse(base + ["--epochs", "3", "--out", a]), log=quiet)
        T.train(T.parse(base + ["--epochs", "1", "--out", b]), log=quiet)
        T.train(T.parse(base + ["--epochs", "3", "--out", b]), log=quiet)
        wa, wb = (torch.load(Path(d) / "last.pt")["model"] for d in (a, b))
        assert all(torch.equal(wa[k], wb[k]) for k in wa)
        try:
            T.train(T.parse(base + ["--epochs", "4", "--out", b, "--lr", "0.001"]), log=quiet)
        except SystemExit:
            pass
        else:
            raise AssertionError("a resume with another lr must be refused")
    for bad in (["--model", "nope"], ["--model", "refine", "--core", "lstm"]):
        try:
            T.parse(bad)
        except SystemExit:
            continue
        raise AssertionError(bad)


def test_truncated_checkpoint_and_device_change():
    base = ["--model", "b3", "--device", "cpu", "--batch-size", "16", "--max-steps", "1",
            "--limit-train", "32", "--limit-val", "16"]
    lines = []
    with tempfile.TemporaryDirectory() as root:
        args = lambda n, *more: T.parse(base + ["--epochs", str(n), "--runs-root", root, *more])  # noqa: E731
        T.train(args(2), log=lines.append)
        out = Path(args(2).out)
        assert out == Path(root) / "cand_b3_b3_s0"
        want = torch.load(out / "last.pt")["model"]
        blob = (out / "last.pt").read_bytes()
        (out / "last.pt").write_bytes(blob[: len(blob) // 2])          # killed while writing epoch 2
        T.train(args(2), log=lines.append)
        assert any("unreadable" in x for x in lines) and any("after epoch 1" in x for x in lines)
        got = torch.load(out / "last.pt")["model"]
        assert all(torch.equal(want[k], got[k]) for k in want)
        try:
            T.train(args(3, "--device", "meta"), log=lines.append)
        except (SystemExit, NotImplementedError, RuntimeError) as err:
            assert isinstance(err, SystemExit) and "device" in str(err), err
        else:
            raise AssertionError("a resume on another device must be refused")
        for name in ("last.pt", "prev.pt"):
            (out / name).write_bytes(b"broken")
        try:
            T.train(args(3), log=lines.append)
        except SystemExit:
            pass
        else:
            raise AssertionError("must not silently restart when no checkpoint is readable")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name, flush=True)
