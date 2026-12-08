"""Animated view of one window: the game-state graph, the true future and each model's forecast.

    from viz.forecast_viz import ForecastViz
    v = ForecastViz(item, {"B3": pred_b3, "kin": pred_kin}, title="dfl_J03WN1, window 512")
    v.save("out.gif")             # .gif (Pillow) or .mp4 (needs ffmpeg)
    v.summary("out.png")          # one still: observed tracks, true future, every forecast

`item` is one loader item (a dict of arrays or tensors without a batch axis, or a batch of size 1);
forecasts are (20, 23, 2) arrays in metres, in the item's frame (the team in possession attacks +x).

What is drawn:
- Nodes: 22 players coloured by team (in possession / out of possession) and the ball. Untracked
  agents are not drawn. Observed frames show where agents were; forecast frames show the true
  positions (filled) and each model's predicted positions (hollow, one marker shape per model).
- Edges: the game-state graph between agents closer than `radius` metres (fainter when further
  apart), on observed or true positions. The models' encoders use a fully connected graph; the
  radius keeps the picture readable.
- Trails: the last `trail` seconds of observed motion; in the forecast, the true path so far and
  each model's whole predicted path (dashed).
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation, patches  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

HZ = 5
BALL_TYPE = 2
COLORS = {0: "#2a6fdb", 1: "#e8590c", 2: "#111111"}      # in possession, out of possession, ball
TEAM_NAMES = {0: "in possession", 1: "out of possession", 2: "ball"}
MODEL_MARKERS = ["s", "^", "D", "v", "P", "X"]
MODEL_DASHES = [(0, (4, 2)), (0, (1, 1.5)), (0, (6, 2, 1, 2)), (0, (2, 2)), (0, (8, 3)), (0, (3, 1, 1, 1))]
PITCH = (105.0, 68.0)


def to_numpy(item: dict) -> dict:
    """Arrays without a batch axis, whichever form the item came in."""
    out = {k: v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v) for k, v in item.items()}
    if out["x_obs"].ndim == 4:                       # (1, T, N, F): a batch of one
        if out["x_obs"].shape[0] != 1:
            raise ValueError("pass one window, not a batch of several")
        out = {k: v[0] for k, v in out.items()}
    return out


def window_errors(pred: np.ndarray, item: dict) -> dict:
    """ADE over the 4 s forecast for this window, players and ball, in metres (nan if no target)."""
    err = np.linalg.norm(pred - item["y_fut"], axis=-1)                               # (20, 23)
    is_ball = item["agent_type"] == BALL_TYPE
    out = {}
    for name, agents in (("player", ~is_ball), ("ball", is_ball)):
        m = item["mask_fut"] & agents[None, :]
        out[name] = float(err[m].mean()) if m.any() else float("nan")
    return out


def draw_pitch(ax, length: float = PITCH[0], width: float = PITCH[1]):
    """Pitch lines in metres, centred at (0, 0)."""
    L, W = length / 2, width / 2
    ax.add_patch(patches.Rectangle((-L - 3, -W - 3), length + 6, width + 6, color="#e9f3e3", zorder=0))
    kw = dict(color="#a7bfa0", lw=1.2, zorder=1)
    ax.plot([-L, L, L, -L, -L], [-W, -W, W, W, -W], **kw)
    ax.plot([0, 0], [-W, W], **kw)
    ax.add_patch(patches.Circle((0, 0), 9.15, fill=False, **kw))
    for s in (-1, 1):
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            x = s * (L - depth)
            ax.plot([s * L, x, x, s * L], [-half, -half, half, half], **kw)
        ax.plot([s * L, s * (L + 1.5), s * (L + 1.5), s * L], [-3.66, -3.66, 3.66, 3.66], **kw)
    ax.annotate("", xy=(14, -W - 1.8), xytext=(-14, -W - 1.8),
                arrowprops=dict(arrowstyle="->", color="#7a8f74", lw=1.2), zorder=1)
    ax.text(0, -W - 2.6, "attack direction of the team in possession", ha="center", va="top",
            fontsize=7, color="#7a8f74")
    ax.set_xlim(-L - 3, L + 3)
    ax.set_ylim(-W - 5, W + 3)
    ax.set_aspect("equal")
    ax.axis("off")


@dataclass
class Frame:
    step: int           # -19..0 observed (0 = last observed), 1..20 forecast
    seconds: float
    observed: bool


class ForecastViz:
    def __init__(self, item: dict, forecasts: dict | None = None, title: str = "", radius: float = 15.0,
                 trail: float = 2.0, show_edges: bool = True, observed_steps: int = 20, zoom: bool = False):
        self.item = to_numpy(item)
        self.forecasts = {k: np.asarray(v, dtype=float) for k, v in (forecasts or {}).items()}
        for name, f in self.forecasts.items():
            if f.shape != self.item["y_fut"].shape:
                raise ValueError(f"forecast {name!r} has shape {f.shape}, expected {self.item['y_fut'].shape}")
        self.title, self.radius, self.show_edges, self.zoom = title, radius, show_edges, zoom
        self.trail = int(round(trail * HZ))
        obs = self.item["obs_pos"].shape[0]
        first = obs - min(observed_steps, obs)
        self.frames = [Frame(t - (obs - 1), (t - (obs - 1)) / HZ, True) for t in range(first, obs)]
        self.frames += [Frame(k, k / HZ, False) for k in range(1, self.item["y_fut"].shape[0] + 1)]
        self.types = self.item["agent_type"]
        self.errors = {name: window_errors(f, self.item) for name, f in self.forecasts.items()}

    # ------------------------------------------------------------------ positions per frame
    def state(self, frame: Frame):
        """(positions (23, 2), visible (23,)) of the drawn state: observed, else the true future."""
        if frame.observed:
            t = self.item["obs_pos"].shape[0] - 1 + frame.step
            return self.item["obs_pos"][t], self.item["mask_obs"][t]
        k = frame.step - 1
        return self.item["y_fut"][k], self.item["mask_fut"][k]

    def seen(self):
        return self.item["mask_obs"].any(axis=0)

    def edges(self, pos, visible):
        idx = np.flatnonzero(visible)
        if len(idx) < 2:
            return np.zeros((0, 2, 2)), np.zeros(0)
        p = pos[idx]
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)
        a, b = np.nonzero(np.triu(d < self.radius, k=1))
        return np.stack([p[a], p[b]], axis=1), 1 - d[a, b] / self.radius

    # ------------------------------------------------------------------ drawing
    def _setup(self, fig_width: float = 10.0):
        fig, ax = plt.subplots(figsize=(fig_width, fig_width * 0.72))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.11)
        draw_pitch(ax)
        if self.zoom:
            ax.set_xlim(*self.bounds[0])
            ax.set_ylim(*self.bounds[1])
        return fig, ax

    @property
    def bounds(self):
        """x and y limits around every drawn position, at the pitch's aspect ratio, inside the pitch view."""
        seen = self.seen()
        pts = [self.item["obs_pos"][:, seen][self.item["mask_obs"][:, seen]],
               self.item["y_fut"][:, seen][self.item["mask_fut"][:, seen]]]
        pts += [f[:, seen].reshape(-1, 2) for f in self.forecasts.values()]
        p = np.concatenate(pts)
        lo, hi = p.min(0) - 6.0, p.max(0) + 6.0           # 6 m margin
        centre, half = (lo + hi) / 2, (hi - lo) / 2
        aspect = PITCH[1] / PITCH[0]
        half = np.maximum(half, [half[1] / aspect, half[0] * aspect])          # keep the pitch's shape
        view = np.array([[-PITCH[0] / 2 - 3, PITCH[0] / 2 + 3], [-PITCH[1] / 2 - 5, PITCH[1] / 2 + 3]])
        half = np.minimum(half, (view[:, 1] - view[:, 0]) / 2)
        centre = np.clip(centre, view[:, 0] + half, view[:, 1] - half)
        return np.stack([centre - half, centre + half], axis=1)

    def _legend(self, ax):
        handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[t], markersize=7, label=TEAM_NAMES[t])
                   for t in (0, 1, 2)]
        handles.append(plt.Line2D([], [], color="#555", lw=2, label="observed / true path"))
        for i, name in enumerate(self.forecasts):
            e = self.errors[name]
            handles.append(plt.Line2D([], [], marker=MODEL_MARKERS[i % 6], ls=MODEL_DASHES[i % 6], color="#555",
                                      markerfacecolor="white", markersize=7,
                                      label=f"{name}: ADE players {e['player']:.2f} m, ball {e['ball']:.2f} m"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=3, fontsize=7.5,
                  frameon=False, handlelength=2.6)

    def _header(self):
        phase = "transition" if bool(self.item.get("is_transition", False)) else "settled"
        return f"{self.title}  ({phase})" if self.title else phase

    def summary(self, path=None, fig_width: float = 10.0):
        """One still image: observed tracks, the whole true future and every forecast."""
        fig, ax = self._setup(fig_width)
        obs, mobs = self.item["obs_pos"], self.item["mask_obs"]
        fut, mfut = self.item["y_fut"], self.item["mask_fut"]
        last = self.item["last_pos"]
        for n in np.flatnonzero(self.seen()):
            c = COLORS[int(self.types[n])]
            ax.plot(obs[mobs[:, n], n, 0], obs[mobs[:, n], n, 1], color=c, lw=1, alpha=0.35, zorder=2)
            true_path = np.concatenate([last[n][None], fut[mfut[:, n], n]])
            ax.plot(true_path[:, 0], true_path[:, 1], color=c, lw=2, alpha=0.9, zorder=3)
            for i, f in enumerate(self.forecasts.values()):
                fp = np.concatenate([last[n][None], f[:, n]])
                ax.plot(fp[:, 0], fp[:, 1], color=c, lw=1.3, ls=MODEL_DASHES[i % 6], alpha=0.9, zorder=4)
                ax.scatter(*f[-1, n], marker=MODEL_MARKERS[i % 6], facecolor="white", edgecolor=c, s=36, zorder=6)
        self._nodes(ax, last, self.seen(), filled=True)
        ax.set_title(self._header() + "\nthin: observed 4 s; thick: true next 4 s; dashed: forecasts "
                     "(marker at 4 s); dots: last observed positions", fontsize=9)
        self._legend(ax)
        if path is not None:
            fig.savefig(path, dpi=130)
            plt.close(fig)
        return fig

    def _nodes(self, ax, pos, visible, filled=True, marker="o", size=60, zorder=7):
        idx = np.flatnonzero(visible)
        colors = [COLORS[int(self.types[n])] for n in idx]
        return ax.scatter(pos[idx, 0], pos[idx, 1], s=size if not filled else
                          [90 if self.types[n] == BALL_TYPE else size for n in idx],
                          c=colors if filled else "white", edgecolors="white" if filled else colors,
                          linewidths=1.0 if filled else 1.4, marker=marker, zorder=zorder)

    def animation(self, fps: int = 5, fig_width: float = 10.0):
        """A matplotlib FuncAnimation over the observed and forecast steps."""
        fig, ax = self._setup(fig_width)
        self._legend(ax)
        title = ax.set_title("", fontsize=10)
        edge_lines = LineCollection([], colors="#4d4d4d", linewidths=0.8, zorder=2)
        ax.add_collection(edge_lines)
        trails = LineCollection([], linewidths=1.6, zorder=3)
        ax.add_collection(trails)
        pred_paths = [LineCollection([], linewidths=1.2, linestyles=MODEL_DASHES[i % 6], zorder=4)
                      for i in range(len(self.forecasts))]
        for p in pred_paths:
            ax.add_collection(p)
        dynamic = []

        obs, mobs = self.item["obs_pos"], self.item["mask_obs"]
        fut, mfut, last = self.item["y_fut"], self.item["mask_fut"], self.item["last_pos"]
        seen = self.seen()

        def update(i):
            for artist in dynamic:
                artist.remove()
            dynamic.clear()
            frame = self.frames[i]
            pos, visible = self.state(frame)
            if self.show_edges:
                segs, strength = self.edges(pos, visible)
                edge_lines.set_segments(segs)
                edge_lines.set_alpha(None)
                edge_lines.set_color([(0.3, 0.3, 0.3, 0.12 + 0.45 * s) for s in strength])
            segs, colors = [], []
            T = obs.shape[0]
            for n in np.flatnonzero(seen):
                c = COLORS[int(self.types[n])]
                if frame.observed:
                    t = T - 1 + frame.step
                    lo = max(0, t - self.trail)
                    ok = mobs[lo:t + 1, n]
                    pts = obs[lo:t + 1, n][ok]
                else:
                    k = frame.step
                    pts = np.concatenate([last[n][None], fut[:k, n][mfut[:k, n]]])
                if len(pts) > 1:
                    segs.append(pts)
                    colors.append(matplotlib.colors.to_rgba(c, 0.55 if frame.observed else 0.9))
            trails.set_segments(segs)
            trails.set_color(colors)
            for j, f in enumerate(self.forecasts.values()):
                if frame.observed:
                    pred_paths[j].set_segments([])
                    continue
                psegs = [np.concatenate([last[n][None], f[:, n]]) for n in np.flatnonzero(seen)]
                pred_paths[j].set_segments(psegs)
                pred_paths[j].set_color([matplotlib.colors.to_rgba(COLORS[int(self.types[n])], 0.45)
                                         for n in np.flatnonzero(seen)])
                dynamic.append(self._nodes(ax, f[frame.step - 1], seen, filled=False,
                                           marker=MODEL_MARKERS[j % 6], size=46, zorder=6))
            dynamic.append(self._nodes(ax, pos, visible & seen, filled=True))
            when = f"t = {frame.seconds:+.1f} s, " + ("observed" if frame.observed else "forecast (true positions filled)")
            title.set_text(f"{self._header()}\n{when}")
            return []

        anim = animation.FuncAnimation(fig, update, frames=len(self.frames), interval=1000 / fps, blit=False)
        anim._fig = fig
        return anim

    def save(self, path, fps: int = 5, dpi: int = 90, fig_width: float = 10.0):
        """Write the animation: .gif (Pillow, no extra install) or .mp4 (ffmpeg)."""
        path = str(path)
        anim = self.animation(fps=fps, fig_width=fig_width)
        if path.endswith(".gif"):
            writer = animation.PillowWriter(fps=fps)
        elif path.endswith(".mp4"):
            writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
        else:
            raise ValueError("use a .gif or .mp4 path (or summary() for a .png)")
        anim.save(path, writer=writer, dpi=dpi)
        plt.close(anim._fig)
        return path
