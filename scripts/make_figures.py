"""Figures for the README and the report, from the data-v2 runs in runs/colab_v2/.

    HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2 python3 scripts/make_figures.py                 # docs/figures/*.png
    HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2 python3 scripts/make_figures.py --allow-test     # + test examples
    HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2 python3 scripts/make_figures.py --out final_report/figures --format pdf

Reads `train` and `val`; the test-set examples need --allow-test (`test` is held out for final numbers).
"""
import argparse
import json
import sys
from pathlib import Path  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from candidate_architectures.inputs import DampedVelocity  # noqa: E402
from htf.baselines import constant_velocity  # noqa: E402
from htf.data import DATA_ROOT, SoccerWindows, make_loader  # noqa: E402
from htf.models import to_device  # noqa: E402
from viz.forecast_viz import draw_pitch  # noqa: E402
from viz.models import load_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
EXT = "png"
RUNS = {"Temporal HRM": "cand_thrm2_hrm_s0", "Single-rate HRM": "cand_thrm2_flat_hrm_s0",
        "Static HRM": "cand_hrm_hist_hrm_s0", "Temporal LSTM": "cand_tlstm2_lstm_s0"}
COL = {"Constant velocity": "#999999", "Damped velocity": "#555555", "Temporal LSTM": "#0072B2",
       "Static HRM": "#009E73", "Single-rate HRM": "#E69F00", "Temporal HRM": "#D55E00"}
STY = {"Constant velocity": ":", "Damped velocity": "--", "Temporal LSTM": "-.", "Static HRM": (0, (5, 1)),
       "Single-rate HRM": (0, (3, 1, 1, 1)), "Temporal HRM": "-"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 8})
T = np.arange(1, 21) * 0.2


def gather(loader, keys):
    out = {k: [] for k in keys}
    for b in loader:
        for k in keys:
            out[k].append(b[k].numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def eda():
    fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.5))
    stats = {}
    for name, pre, c in (("DFL", "dfl", "#0072B2"), ("SkillCorner", "skillcorner", "#E69F00")):
        ds = SoccerWindows(split="train")
        ds = SoccerWindows(split=[k for k in ds.keys if k.startswith(pre)])
        sp, spb, e, m, near = [], [], 0, 0, []
        for b in make_loader(ds, batch_size=512):
            v = torch.linalg.norm(b["x_obs"][:, -1, :, 2:4], dim=-1) * 10
            sp.append(v[:, :22][b["mask_obs"][:, -1, :22]].numpy()); spb.append(v[:, 22].numpy())
            er = torch.linalg.norm(constant_velocity(b) - b["y_fut"], dim=-1)
            mk = b["mask_fut"].float()
            e, m = e + (er * mk)[:, :, :22].sum((0, 2)).numpy(), m + mk[:, :, :22].sum((0, 2)).numpy()
        sp, spb = np.concatenate(sp), np.concatenate(spb)
        stats[name] = dict(windows=len(ds), player=[float(np.percentile(sp, q)) for q in (50, 95)],
                           ball=[float(np.percentile(spb, q)) for q in (50, 95)], cv=(e / m)[[4, 9, 19]].tolist())
        ax[0].hist(sp, bins=np.arange(0, 10.1, .25), density=True, histtype="step", color=c, label=name)
        ax[1].hist(spb, bins=np.arange(0, 30.1, .75), density=True, histtype="step", color=c, label=name)
        ax[2].plot(T, e / m, color=c, label=name)
    ax[0].set(title="(a) Player speed", xlabel="m/s", ylabel="density"); ax[1].set(title="(b) Ball speed", xlabel="m/s")
    ax[2].set(title="(c) Const.-velocity error", xlabel="forecast time (s)", ylabel="error (m)", xticks=range(5))
    ax[0].legend(fontsize=7, handlelength=1.2)
    fig.tight_layout(pad=.3, w_pad=.8); fig.savefig(OUT / f"eda.{EXT}", dpi=200); print(json.dumps(stats, indent=1))


def forecasts(split="val", seeds=range(3)):
    ds = SoccerWindows(split=split); L = list(make_loader(ds, batch_size=128))
    d = gather(L, ["y_fut", "mask_fut", "last_pos", "is_transition"])
    dv = DampedVelocity()
    with torch.no_grad():
        P = {"Constant velocity": torch.cat([constant_velocity(b) for b in L]).numpy(),
             "Damped velocity": torch.cat([b["last_pos"].unsqueeze(1) + dv(b) for b in L]).numpy()}
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        S = {}
        for n, r in RUNS.items():                   # every seed; P[n] is seed 0 (for the examples)
            S[n] = []
            for seed in seeds:
                net = load_run(ROOT / "runs/colab_v2" / r.replace("_s0", f"_s{seed}"))
                net = (net[0] if isinstance(net, tuple) else net).to(dev).eval()
                S[n].append(np.concatenate([net(to_device(b, dev)).cpu().numpy() for b in L]))
            P[n] = S[n][0]
    return ds, d, P, S


def errors(d, P, S):
    fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.62))
    m = d["mask_fut"]
    c = {}
    for n in P:
        runs = S.get(n, [P[n]])                     # learned models: mean over seeds
        e = [np.linalg.norm(p - d["y_fut"], axis=-1) * m for p in runs]
        c[n] = [np.mean([x[:, :, s].sum((0, 2)) for x in e], 0) / m[:, :, s].sum((0, 2))
                for s in (slice(0, 22), slice(22, 23))]
    for n, g in (("Constant velocity", "#AAAAAA"), ("Damped velocity", "#555555"), ("Temporal HRM", COL["Temporal HRM"])):
        ax[0].plot(T, c[n][1], color=g, lw=1.2, label=n); ax[0].plot(T, c[n][0], color=g, lw=1.2, ls="--")
    ax[0].set(title="(a) Ball (solid), players (dashed)", xlabel="forecast time (s)", ylabel="error (m)", xticks=range(5))
    ax[0].legend(fontsize=6, handlelength=1.2, borderpad=0, loc="upper left")
    ax[1].axhline(0, color=COL["Temporal LSTM"], lw=1.2); ax[1].text(4, .02, "Temporal LSTM", fontsize=6, ha="right", va="bottom", color=COL["Temporal LSTM"])
    for n in ("Static HRM", "Single-rate HRM", "Temporal HRM"):
        ax[1].plot(T, c[n][1] - c["Temporal LSTM"][1], color=COL[n], ls=STY[n], lw=1.2, label=n)
    ax[1].set(title="(b) Ball error vs. LSTM", xlabel="forecast time (s)", ylabel="difference (m)", xticks=range(5), ylim=(-1.05, .1))
    ax[1].legend(fontsize=6, handlelength=1.9, loc="lower left", borderpad=0)
    for n in ("Temporal HRM", "Temporal LSTM"):
        h = json.loads((ROOT / "runs/colab_v2" / RUNS[n].replace("_s0", "_s1") / "history.json").read_text())
        x = [e["epoch"] for e in h]
        v = [e["val"]["player/all"]["ADE@4s"] for e in h]
        b = int(np.argmin(v))
        ax[2].plot(x, [e["train_loss"] for e in h], color=COL[n], ls=":", lw=1.2)
        ax[2].plot(x, v, color=COL[n], lw=1.2); ax[2].plot(x[b], v[b], "o", ms=3.5, color=COL[n])
    ax[2].plot([], [], "k:", lw=1.2, label="train loss, all agents"); ax[2].plot([], [], "k-", lw=1.2, label="val. player ADE")
    ax[2].set(title="(c) Training curves", xlabel="epoch", ylabel="m", ylim=(1.7, 3.1))
    for n in ("Temporal HRM", "Temporal LSTM"):
        ax[2].plot([], [], color=COL[n], lw=3, label=n)
    ax[2].legend(fontsize=6, handlelength=1.3, borderpad=0, labelspacing=.25)
    fig.tight_layout(pad=.3, w_pad=.6)
    fig.savefig(OUT / f"results.{EXT}", dpi=200)


def examples(ds, d, P, name="examples"):
    """Windows at the 5th and 95th percentile of ball ADE, among those where the ball moves >= 15 m."""
    p, m = P["Temporal HRM"], d["mask_fut"]
    e = np.linalg.norm(p - d["y_fut"], axis=-1)
    ball = (e * m)[:, :, 22].sum(1) / m[:, :, 22].sum(1)
    pl = (e * m)[:, :, :22].sum((1, 2)) / m[:, :, :22].sum((1, 2))
    ok = np.where(np.linalg.norm(d["y_fut"][:, -1, 22] - d["last_pos"][:, 22], axis=-1) >= 15)[0]
    o = ok[np.argsort(ball[ok])]
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.85))
    for a, q, t in ((ax[0], .05, "(a) Successful"), (ax[1], .95, "(b) Unsuccessful")):
        i = int(o[int(q * len(o))]); it = ds[i]
        obs, mo = np.asarray(it["obs_pos"]), np.asarray(it["mask_obs"]); ty = np.asarray(it["agent_type"])
        draw_pitch(a)
        for x in list(a.texts):
            x.remove()
        for n in range(23):
            if not mo[-1, n]:
                continue
            c = {0: "#0072B2", 1: "#D55E00", 2: "#000000"}[int(ty[n])]; lw = 1.5 if n == 22 else .9
            o4 = obs[mo[:, n], n]; y = np.vstack([obs[-1, n], d["y_fut"][i, m[i, :, n], n]]); z = np.vstack([obs[-1, n], p[i, :, n]])
            a.plot(*o4.T, color=c, lw=.6, alpha=.35, zorder=3); a.plot(*y.T, color=c, lw=lw, zorder=5)
            a.plot(*z.T, color=c, lw=lw, ls=(0, (2, 1.2)), zorder=6); a.plot(*obs[-1, n], "o", color=c, ms=2.6 if n < 22 else 3.4, zorder=7)
        a.set(xlim=(-54, 54), ylim=(-36, 36), aspect="equal"); a.axis("off")
        ph = "transition" if d["is_transition"][i] else "settled"
        a.set_title(f"{t}: players {pl[i]:.1f} m, ball {ball[i]:.1f} m", fontsize=7.5)
        print(t, "window", i, ph, "player", pl[i].round(2), "ball", ball[i].round(2), "of", len(o),
              "ball net move true", np.linalg.norm(d["y_fut"][i, -1, 22] - d["last_pos"][i, 22]).round(1),
              "pred", np.linalg.norm(p[i, -1, 22] - d["last_pos"][i, 22]).round(1))
    fig.tight_layout(pad=.5, w_pad=.5); fig.savefig(OUT / f"{name}.{EXT}", dpi=200)
    tr, pr = (np.linalg.norm(a[:, -1, 22] - d["last_pos"][:, 22], axis=-1) for a in (d["y_fut"], p))
    print("median net ball displacement true/pred", np.median(tr).round(1), np.median(pr).round(1), "90th", np.percentile(tr, 90).round(1), np.percentile(pr, 90).round(1))


def training_curves():
    """The final model's three seeds: training loss and validation ADE per epoch, players and ball."""
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.9))
    for seed, c in zip(range(3), ("#D55E00", "#E69F00", "#8C3A00")):
        h = json.loads((ROOT / f"runs/colab_v2/cand_thrm2_hrm_s{seed}/history.json").read_text())
        x = [e["epoch"] for e in h]
        p, b = [e["val"]["player/all"]["ADE@4s"] for e in h], [e["val"]["ball/all"]["ADE@4s"] for e in h]
        k = int(np.argmin(p))
        ax[0].plot(x, [e["train_loss"] for e in h], ":", color=c, lw=1.1)
        ax[0].plot(x, p, color=c, lw=1.1, label=f"seed {seed}"); ax[0].plot(x[k], p[k], "o", ms=3.5, color=c)
        ax[1].plot(x, b, color=c, lw=1.1); ax[1].plot(x[k], b[k], "o", ms=3.5, color=c)
    ax[0].plot([], [], "k:", lw=1.1, label="training loss (all agents)")
    ax[0].set(title="(a) Players: val. ADE (solid), training loss (dotted)", xlabel="epoch", ylabel="m", ylim=(1.7, 3.0))
    ax[1].set(title="(b) Ball: validation ADE", xlabel="epoch", ylabel="m")
    ax[0].legend(fontsize=6, handlelength=1.5)
    fig.tight_layout(pad=.3, w_pad=.8); fig.savefig(OUT / f"training_curve.{EXT}", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--format", default="png", choices=["png", "pdf"])
    ap.add_argument("--allow-test", action="store_true", help="also draw two test-set examples")
    a = ap.parse_args()
    assert DATA_ROOT.name == "v2", "set HTF_DATA_ROOT to data v2"
    OUT, EXT = Path(a.out), a.format
    OUT.mkdir(parents=True, exist_ok=True)
    eda(); training_curves()
    ds, d, P, S = forecasts(); errors(d, P, S); examples(ds, d, P)
    if a.allow_test:
        ds, d, P, _ = forecasts("test", seeds=[0]); examples(ds, d, P, name="test_examples")
