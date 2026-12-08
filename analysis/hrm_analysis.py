"""Is the HRM core using its hierarchy? Five measurements on a trained HRM checkpoint.

    python3 -m analysis.hrm_analysis --run runs/hrmhist_s0_full --control runs/b3_s0_full
    python3 -m analysis.hrm_analysis --run runs/cand_refine_hrm_s0 --control runs/b3_s0_long --quick

Writes analysis/output/<run name>/report.md (tables and verdicts), results.json and figures.png.
Everything is measured on `val` (probes are fitted on a sample of `train`); nothing is retrained.

1. Knockouts: switch off one part at test time (analysis/hrm_trace.py) and measure the change in
   player and ball ADE@4s. A part whose removal changes nothing is not being used.
2. Iteration dynamics: how much z_L and z_H change at each step and segment, and how far the
   forecast moves between segments. HRM's premise is that refinement does work.
3. Low-level attention: how attention is spread over self, teammates, opponents and the ball, and
   by distance. Local interaction would show up as attention concentrated on nearby agents.
4. Slowness: how much each state changes between consecutive windows 1 s apart, relative to two
   random windows. A "slow" module should change less than the fast one.
5. Probes: ridge regressions from each state to player-level and team-level quantities (now and
   4 s ahead), compared with the same probe on the encoder output and on the B3 control's encoder
   output. A specialised high level should carry team-level information better than pooled agent
   states. Probes show what is decodable, not what the model uses; the knockouts show use.

Use the data version the runs were trained on (HTF_DATA_ROOT). Seed-to-seed noise (findings.md):
about 0.02 m on players and 0.1 m on the ball; smaller knockout effects are within noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from htf.data import DATA_ROOT, SoccerWindows, make_loader
from htf.metrics import ErrorMeter
from htf.models import to_device

from .hrm_trace import Knockout, load_hrm, trace

ROOT = Path(__file__).resolve().parent
NOISE = {"player": 0.02, "ball": 0.1}
DIST_BINS = [0, 5, 10, 20, 40, 200]


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def knockouts(model) -> list:
    kos = [Knockout(), Knockout(high="shuffle"), Knockout(high="zero"), Knockout(interaction=False),
           Knockout(edge_bias=False), Knockout(pool=False), Knockout(context=False)]
    if type(model).__name__ == "TemporalHRM":         # no history read, steps are time, no segments
        return kos
    core = model.core
    if core.history:
        kos.append(Knockout(history=False))
    kos += [Knockout(steps=core.t_steps), Knockout(segments=1)]
    return kos


# ---------------------------------------------------------------- probe targets (numpy, per window)
def team_targets(b: dict) -> dict:
    """Per (window, slot) quantities for slots 0 (in possession), 1 (out of possession), 2 (ball)."""
    pos, m = b["obs_pos"].numpy(), b["mask_obs"].numpy()
    fut, mf = b["y_fut"].numpy(), b["mask_fut"].numpy()
    types = b["agent_type"].numpy()
    out = {"velocity now": [], "spread now": [], "displacement 4 s": [], "ok": []}
    for s in range(3):
        sel = (types == s) & m[:, -1] & m[:, -3] & mf[:, -1]                           # (B,N)
        w = sel.astype(float)
        cnt = np.maximum(w.sum(1, keepdims=True), 1)
        mean = lambda a: (a * w[..., None]).sum(1) / cnt                               # noqa: E731
        now = mean(pos[:, -1])
        out["velocity now"].append((now - mean(pos[:, -3])) / 0.4)
        spread = np.sqrt(np.maximum(mean(pos[:, -1] ** 2) - now ** 2, 0))
        out["spread now"].append(spread)
        out["displacement 4 s"].append(mean(fut[:, -1]) - now)
        out["ok"].append(sel.sum(1) >= (1 if s == 2 else 5))
    return {k: np.stack(v, 1) for k, v in out.items()}                                # (B,3,...)


def player_targets(b: dict) -> dict:
    pos, m, fut, mf = (b[k].numpy() for k in ("obs_pos", "mask_obs", "y_fut", "mask_fut"))
    types = b["agent_type"].numpy()
    ball = pos[:, -1, 22:23]                                                           # slot 22 = ball
    return {"speed now": np.linalg.norm(pos[:, -1] - pos[:, -3], axis=-1, keepdims=True) / 0.4,
            "distance to ball now": np.linalg.norm(pos[:, -1] - ball, axis=-1, keepdims=True),
            "displacement 4 s": fut[:, -1] - pos[:, -1],
            "ok": (types != 2) & m[:, -1] & m[:, -3] & mf[:, -1]}


# ---------------------------------------------------------------- ridge probes
def ridge_r2(Xtr, Ytr, Xte, Yte, lambdas=(1e-2, 1e-1, 1, 10, 100, 1000)):
    """R² on the test rows (mean over target dims); lambda picked on a held-out 20% of training rows."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    rng = np.random.default_rng(0)
    hold = rng.random(len(Xtr)) < 0.2

    def fit(X, Y, lam):
        Xb = np.hstack([X, np.ones((len(X), 1))])
        A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
        A[-1, -1] -= lam
        return np.linalg.solve(A, Xb.T @ (Y - ym))

    def pred(W, X):
        return np.hstack([X, np.ones((len(X), 1))]) @ W + ym

    def r2(Y, P):
        return float(np.mean(1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0).clip(1e-9)))

    best = max(lambdas, key=lambda lam: r2(Ytr[hold], pred(fit(Xtr[~hold], Ytr[~hold], lam), Xtr[hold])))
    return r2(Yte, pred(fit(Xtr, Ytr, best), Xte))


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


# ---------------------------------------------------------------- one pass over a split
def collect(model, control, loader, device, kos=None, probe_only=False):
    """Representations and targets for probes and slowness; knockout errors and dynamics on val."""
    reps = {k: [] for k in ("z_H", "z_L", "x", "b3")}
    tgt_team, tgt_player, meta = [], [], []
    meters = {ko.label(): ErrorMeter() for ko in (kos or [])}
    dyn = {"z_L": [], "z_H": [], "segments": []}
    attn_rel = {"self": 0.0, "teammate": 0.0, "opponent": 0.0, "ball": 0.0}
    attn_dist = np.zeros(len(DIST_BINS) - 1)
    attn_dist_uniform = np.zeros(len(DIST_BINS) - 1)
    n_queries = 0
    for raw in loader:
        b = to_device(raw, device)
        full = trace(model, b)
        reps["z_H"].append(full.get("z_H_now", full["z_H"][-1]).float().cpu().numpy())
        reps["z_L"].append(full.get("z_L_now", full["z_L"][-1]).float().cpu().numpy())
        reps["x"].append(full["x"].float().cpu().numpy())
        if control is not None:
            with torch.no_grad():
                reps["b3"].append(control.encoder(b).float().cpu().numpy())
        tgt_team.append(team_targets(raw))
        tgt_player.append(player_targets(raw))
        meta.append({k: raw[k].numpy() for k in ("seq", "k", "flipped", "agent_type", "is_transition")})
        if probe_only:
            continue
        # knockouts
        perm = torch.roll(torch.arange(len(raw["x_obs"]), device=device), 1)
        for ko in kos:
            pred = full["forecasts"][-1] if ko.label() == "full model" else trace(model, b, ko, perm)["forecasts"][-1]
            meters[ko.label()].update(pred, b)
        # iteration dynamics: relative change of each update, over tracked agents
        seen = full["seen"].unsqueeze(-1).float()
        rel = lambda a, p, w: (((a - p) ** 2 * w).sum() / ((a ** 2) * w).sum().clamp_min(1e-12)).sqrt().item()  # noqa: E731
        dyn["z_L"].append([rel(a, p, seen) for p, a in zip(full["z_L"], full["z_L"][1:])])
        ones = torch.ones_like(full["z_H"][0][..., :1])
        dyn["z_H"].append([rel(a, p, ones) for p, a in zip(full["z_H"], full["z_H"][1:])])
        mf = b["mask_fut"].unsqueeze(-1).float()
        dyn["segments"].append([((torch.linalg.norm(a - p, dim=-1, keepdim=True) * mf).sum() / mf.sum()).item()
                                for p, a in zip(full["forecasts"], full["forecasts"][1:])])
        # low-level attention in the last step: mass by relation and by distance (players as queries)
        att = full["attn"].mean(1).float().cpu().numpy()                                # (B,N,N)
        types, team = raw["agent_type"].numpy(), raw["team"].numpy()
        pos, m = raw["obs_pos"][:, -1].numpy(), raw["mask_obs"].any(1).numpy()
        dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
        for i in range(att.shape[0]):
            for q in np.flatnonzero(m[i] & (types[i] != 2)):
                keys = np.flatnonzero(m[i])
                w = att[i, q, keys]
                rel_kind = np.where(keys == q, "self", np.where(types[i, keys] == 2, "ball",
                                    np.where(team[i, keys] == team[i, q], "teammate", "opponent")))
                for kind in attn_rel:
                    attn_rel[kind] += w[rel_kind == kind].sum()
                others = keys != q
                bins = np.digitize(dist[i, q, keys[others]], DIST_BINS) - 1
                np.add.at(attn_dist, bins, w[others])
                np.add.at(attn_dist_uniform, bins, 1.0 / len(keys))
                n_queries += 1
    cat = lambda xs: np.concatenate(xs) if xs else None                                 # noqa: E731
    out = {"reps": {k: cat(v) for k, v in reps.items()},
           "team": {k: cat([t[k] for t in tgt_team]) for k in tgt_team[0]},
           "player": {k: cat([t[k] for t in tgt_player]) for k in tgt_player[0]},
           "meta": {k: cat([t[k] for t in meta]) for k in meta[0]}}
    if not probe_only:
        out["errors"] = {k: {(a, p): v for (a, p), v in mtr.compute().items()} for k, mtr in meters.items()}
        out["dynamics"] = {k: np.mean(v, 0) for k, v in dyn.items()}
        n = max(n_queries, 1)
        out["attention"] = {"relation": {k: v / n for k, v in attn_rel.items()},
                            "distance": attn_dist / n, "distance_uniform": attn_dist_uniform / n}
    return out


def team_features(d: dict, slot: int) -> dict:
    """Per-window features for one slot: z_H, and team means of z_L, x, and the B3 control's x."""
    sel = d["meta"]["agent_type"] == slot
    w = sel[..., None].astype(float)
    mean = lambda r: (r * w).sum(1) / np.maximum(w.sum(1), 1)                           # noqa: E731
    feats = {"HRM high level z_H": d["reps"]["z_H"][:, slot], "HRM low level z_L (mean)": mean(d["reps"]["z_L"]),
             "HRM encoder x (mean)": mean(d["reps"]["x"])}
    if d["reps"]["b3"] is not None:
        feats["B3 encoder x (mean)"] = mean(d["reps"]["b3"])
    return feats


def probes(tr: dict, va: dict) -> dict:
    res = {}
    for slot, name in ((0, "team in possession"), (1, "team out of possession"), (2, "ball")):
        ftr, fva = team_features(tr, slot), team_features(va, slot)
        oktr, okva = tr["team"]["ok"][:, slot], va["team"]["ok"][:, slot]
        for target in ("velocity now", "spread now", "displacement 4 s"):
            if slot == 2 and target == "spread now":
                continue
            Ytr, Yva = tr["team"][target][oktr, slot], va["team"][target][okva, slot]
            res[(name, target)] = {f: ridge_r2(ftr[f][oktr], Ytr, fva[f][okva], Yva) for f in ftr}
    oktr, okva = tr["player"]["ok"], va["player"]["ok"]
    pick = {"HRM low level z_L": "z_L", "HRM encoder x": "x", "B3 encoder x": "b3"}
    for target in ("speed now", "distance to ball now", "displacement 4 s"):
        Ytr, Yva = tr["player"][target][oktr], va["player"][target][okva]
        res[("individual players", target)] = {
            f: ridge_r2(tr["reps"][k][oktr], Ytr, va["reps"][k][okva], Yva)
            for f, k in pick.items() if tr["reps"][k] is not None}
    # window phase from the high level (3 slots) vs mean encoder output
    lab_tr, lab_va = tr["meta"]["is_transition"].astype(float), va["meta"]["is_transition"].astype(float)
    feats = {"HRM high level z_H (3 slots)": lambda d: d["reps"]["z_H"].reshape(len(d["reps"]["z_H"]), -1),
             "HRM encoder x (mean)": lambda d: d["reps"]["x"].mean(1)}
    if tr["reps"]["b3"] is not None:
        feats["B3 encoder x (mean)"] = lambda d: d["reps"]["b3"].mean(1)
    res[("window", "transition (AUC)")] = {}
    for f, get in feats.items():
        Xtr, Xva = get(tr), get(va)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xb = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
        W = np.linalg.solve(Xb.T @ Xb + 10 * np.eye(Xb.shape[1]), Xb.T @ lab_tr)
        res[("window", "transition (AUC)")][f] = auc(np.hstack([(Xva - mu) / sd, np.ones((len(Xva), 1))]) @ W, lab_va)
    return res


def slowness(va: dict) -> dict:
    """Change between consecutive windows (1 s apart, same sequence, same possession) / random pairs."""
    meta = va["meta"]
    key = {(int(s), int(k)): i for i, (s, k) in enumerate(zip(meta["seq"], meta["k"]))}
    pairs = [(i, key[(int(s), int(k) + 1)]) for i, (s, k) in enumerate(zip(meta["seq"], meta["k"]))
             if (int(s), int(k) + 1) in key]
    pairs = [(i, j) for i, j in pairs if meta["flipped"][i] == meta["flipped"][j]
             and (meta["agent_type"][i] == meta["agent_type"][j]).all()]
    if len(pairs) < 20:
        return {"pairs": len(pairs)}
    i, j = np.array(pairs).T
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(meta["seq"]), (2, 4000))
    out = {"pairs": len(pairs)}
    feats = {"HRM high level z_H (team slots)": va["reps"]["z_H"][:, :2].reshape(len(meta["seq"]), -1)}
    for name, key_ in (("HRM low level z_L (team means)", "z_L"), ("HRM encoder x (team means)", "x"),
                       ("B3 encoder x (team means)", "b3")):
        r = va["reps"][key_]
        if r is None:
            continue
        t = meta["agent_type"]
        feats[name] = np.concatenate([(r * (t == s)[..., None]).sum(1) / np.maximum((t == s).sum(1, keepdims=True), 1)
                                      for s in (0, 1)], axis=1)
    for name, f in feats.items():
        f = (f - f.mean(0)) / (f.std(0) + 1e-6)
        out[name] = float(np.linalg.norm(f[i] - f[j], axis=1).mean() / np.linalg.norm(f[a] - f[b], axis=1).mean())
    return out


# ---------------------------------------------------------------- report
def verdicts(res: dict) -> list:
    v = []
    err = res["errors"]
    base = err["full model"]
    delta = lambda k, a: err[k][(a, "all")]["ADE@4s"] - base[(a, "all")]["ADE@4s"]       # noqa: E731
    for k, what in (("high=shuffle", "the high level (another window's z_H)"), ("no interaction", "message passing in the core"),
                    ("segments=1", "refinement segments 2+")):
        if k in err:
            dp, db = delta(k, "player"), delta(k, "ball")
            used = dp > NOISE["player"] or db > NOISE["ball"]
            v.append(f"**{what}:** removing it changes player ADE@4s by {dp:+.3f} m and ball by {db:+.3f} m "
                     f"-> {'used' if used else 'not measurably used (within seed noise)'}.")
    seg = res["dynamics"]["segments"]
    if len(seg) and "segments=1" in err:
        effect = -delta("segments=1", "player"), -delta("segments=1", "ball")    # all segments minus one
        works = effect[0] < -NOISE["player"] or effect[1] < -NOISE["ball"]
        v.append(f"**refinement:** segments 2+ move the forecast by {', '.join(f'{s:.3f}' for s in seg)} m and "
                 f"change its error by {effect[0]:+.3f} m (players) / {effect[1]:+.3f} m (ball) -> "
                 + ("they improve it." if works else "they don't improve it: refinement does no useful work."))
    dl, dh = res["dynamics"]["z_L"], res["dynamics"]["z_H"]
    v.append(f"**iteration:** z_L changes {np.mean(dl[-4:]):.1%} per step in the last steps (first: {dl[0]:.1%}); "
             f"z_H {np.mean(dh[-2:]):.1%} per update in the last updates.")
    sl = res["slowness"]
    if "HRM high level z_H (team slots)" in sl:
        h, low = sl["HRM high level z_H (team slots)"], sl["HRM low level z_L (team means)"]
        v.append(f"**slowness:** between windows 1 s apart z_H moves {h:.2f} of a random pair's distance, "
                 f"team-pooled z_L {low:.2f} -> {'z_H is slower' if h < low - 0.05 else 'no slower than z_L'}.")
    slot_probes = [(k, r) for k, r in res["probes"].items() if k[0] != "individual players"]
    margins = []
    for k, r in slot_probes:
        mine = next(x for f, x in r.items() if f.startswith("HRM high level"))
        margins.append((k, mine - max(x for f, x in r.items() if not f.startswith("HRM high level"))))
    better = [k for k, m in margins if m > 0.02]
    v.append(f"**specialisation:** the high-level state beats every pooled agent representation by more than 0.02 "
             f"on {len(better)} of {len(margins)} team, ball and phase probes"
             + (f" ({'; '.join(f'{a}: {b}' for a, b in better)})" if better else "")
             + ". Largest margin: " + max((f"{m:+.3f} ({a}: {b})" for (a, b), m in margins), key=lambda t: float(t.split()[0]))
             + ".")
    rel = res["attention"]["relation"]
    near = res["attention"]["distance"][:2].sum() / max(res["attention"]["distance_uniform"][:2].sum(), 1e-9)
    v.append(f"**low-level attention:** self {rel['self']:.0%}, teammates {rel['teammate']:.0%}, opponents "
             f"{rel['opponent']:.0%}, ball {rel['ball']:.0%}; agents within 10 m get {near:.1f}x the attention "
             f"a uniform spread would give.")
    return v


def write_report(res: dict, out: Path, args, n_val: int):
    lines = [f"# HRM analysis: `{args.run}`", "",
             f"Data: `{DATA_ROOT}`. Split `{args.split}` ({n_val} windows); probes fitted on {args.probe_train} "
             f"`train` windows. Control: `{args.control or 'none'}`. Seed noise: ~{NOISE['player']} m players, "
             f"~{NOISE['ball']} m ball.", "", "## Verdicts", ""]
    lines += [f"- {x}" for x in verdicts(res)]
    lines += ["", "## 1. Knockouts (ADE@4s, metres; change from the full model)", "",
              "`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific "
              "high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs "
              "it never saw in training, so part of their effect is breakage, not lost information.", "",
              "| knockout | players | Δ | ball | Δ | players, transition | players, settled |", "|---|---:|---:|---:|---:|---:|---:|"]
    base = res["errors"]["full model"]
    for k, e in res["errors"].items():
        p, b_ = e[("player", "all")]["ADE@4s"], e[("ball", "all")]["ADE@4s"]
        lines.append(f"| {k} | {p:.3f} | {p - base[('player', 'all')]['ADE@4s']:+.3f} | {b_:.2f} | "
                     f"{b_ - base[('ball', 'all')]['ADE@4s']:+.2f} | {e[('player', 'transition')]['ADE@4s']:.3f} | "
                     f"{e[('player', 'settled')]['ADE@4s']:.3f} |")
    d = res["dynamics"]
    lines += ["", "## 2. Iteration dynamics", "",
              "Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).", "",
              "- z_L per low-level step: " + ", ".join(f"{x:.3f}" for x in d["z_L"]),
              "- z_H per high-level update: " + ", ".join(f"{x:.3f}" for x in d["z_H"]),
              "- forecast movement between consecutive segments (m): " + ", ".join(f"{x:.3f}" for x in d["segments"]),
              "", "## 3. Low-level attention (last step, players as queries)", ""]
    a = res["attention"]
    lines += ["| self | teammates | opponents | ball |", "|---:|---:|---:|---:|",
              "| " + " | ".join(f"{a['relation'][k]:.1%}" for k in ("self", "teammate", "opponent", "ball")) + " |", "",
              "| distance to the other agent | " + " | ".join(f"{lo}–{hi} m" for lo, hi in zip(DIST_BINS, DIST_BINS[1:])) + " |",
              "|---|" + "---:|" * (len(DIST_BINS) - 1),
              "| attention | " + " | ".join(f"{x:.1%}" for x in a["distance"]) + " |",
              "| uniform spread | " + " | ".join(f"{x:.1%}" for x in a["distance_uniform"]) + " |", "",
              "## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)", "",
              f"{res['slowness'].get('pairs', 0)} pairs of consecutive windows (same sequence and possession).", ""]
    lines += [f"- {k}: {v:.3f}" for k, v in res["slowness"].items() if k != "pairs"]
    lines += ["", "## 5. Probes (R² on val; transition: AUC)", ""]
    feats = sorted({f for r in res["probes"].values() for f in r}, key=lambda f: (not f.startswith("HRM high"), f))
    lines += ["| what | target | " + " | ".join(feats) + " |", "|---|---|" + "---:|" * len(feats)]
    for (who, target), r in res["probes"].items():
        lines.append(f"| {who} | {target} | " + " | ".join(f"{r[f]:.3f}" if f in r else "" for f in feats) + " |")
    lines += ["", "Probes show what is linearly decodable, not what the model uses; knockouts show use."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def figures(res: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    d = res["dynamics"]
    ax[0].plot(range(2, len(d["z_L"]) + 2), d["z_L"], "o-", label="z_L (low level), per step")
    n_steps = (len(d["z_L"]) + 1) // max(len(d["z_H"]) + 1, 1)
    ax[0].plot([n_steps * (i + 2) for i in range(len(d["z_H"]))], d["z_H"], "s-", label="z_H (high level), per update")
    ax[0].set(xlabel="low-level step (all segments)", ylabel="relative change", yscale="log",
              title="How much each update changes the state")
    ax[0].legend(fontsize=8)
    a = res["attention"]
    labels = [f"{lo}–{hi}" for lo, hi in zip(DIST_BINS, DIST_BINS[1:])]
    xs = np.arange(len(labels))
    ax[1].bar(xs - 0.2, a["distance"], 0.4, label="low-level attention")
    ax[1].bar(xs + 0.2, a["distance_uniform"], 0.4, label="uniform spread", color="#bbb")
    ax[1].set(xticks=xs, xticklabels=labels, xlabel="distance to the other agent (m)", ylabel="share of attention",
              title="Where the low level looks (last step)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures.png", dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="HRM run folder (htf, candidate refine, or nas trial)")
    ap.add_argument("--control", default=None, help="a B3 run folder for the 'regular network' comparison")
    ap.add_argument("--split", default="val")
    ap.add_argument("--probe-train", type=int, default=4000, help="train windows to fit the probes on")
    ap.add_argument("--quick", action="store_true", help="512 val and 1000 train windows")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.split in ("test", "metrica"):
        ap.error("analysis runs on val; test and metrica are kept for final numbers")
    if args.quick:
        args.probe_train = 1000
    torch.manual_seed(0)
    model, kind = load_hrm(args.run, args.device)
    control = None
    if args.control:
        from viz.models import load_run
        control, _ = load_run(args.control, args.device)
    out = Path(args.out or ROOT / "output" / Path(args.run).name)
    out.mkdir(parents=True, exist_ok=True)

    val = SoccerWindows(split=args.split)
    if args.quick:
        val = torch.utils.data.Subset(val, range(512))
    train = SoccerWindows(split="train")
    idx = np.random.default_rng(0).choice(len(train), min(args.probe_train, len(train)), replace=False)
    va = collect(model, control, make_loader(val, batch_size=64), args.device, knockouts(model))
    tr = collect(model, control, make_loader(torch.utils.data.Subset(train, sorted(idx)), batch_size=64),
                 args.device, probe_only=True)
    res = {"errors": va["errors"], "dynamics": va["dynamics"], "attention": va["attention"],
           "slowness": slowness(va), "probes": probes(tr, va)}
    write_report(res, out, args, len(val))
    figures(res, out)
    js = {"errors": {k: {f"{a}/{p}": v for (a, p), v in e.items()} for k, e in res["errors"].items()},
          "dynamics": {k: list(map(float, v)) for k, v in res["dynamics"].items()},
          "attention": {"relation": res["attention"]["relation"],
                        "distance": list(map(float, res["attention"]["distance"])),
                        "distance_uniform": list(map(float, res["attention"]["distance_uniform"]))},
          "slowness": res["slowness"], "probes": {f"{a} | {b}": r for (a, b), r in res["probes"].items()},
          "run": args.run, "control": args.control, "data": str(DATA_ROOT), "kind": kind}
    (out / "results.json").write_text(json.dumps(js, indent=1, default=float))
    print((out / "report.md").read_text())
    print(f"wrote {out}/report.md, results.json, figures.png")


if __name__ == "__main__":
    main()
