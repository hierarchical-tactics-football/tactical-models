"""Interchangeable cores between the shared encoder and decoder.

The interface every core follows (frozen; see CLAUDE.md, "Architecture contract"):

    core = SomeCore(d)                 # d = encoder width
    z = core(x_tilde, batch)           # x_tilde (B, N, d) -> z (B, N, core.d_out)
                                       #   or a list of z, one per supervised segment (last = final)

- `batch` is the loader's dict. A core may read any field except the targets (`y_fut`,
  `mask_fut`), and nothing from inside the encoder.
- A core that returns a list gets deep supervision: the training loss is the mean over
  segments, and evaluation uses the last one (see `Forecaster.forward_all`).
- `core.d_out` tells the decoder its input width.
- A core must stay equivariant to agent order and must not mix information into agents that
  were never tracked (`~batch["mask_obs"].any(1)`).
"""

from __future__ import annotations

import torch
from torch import nn


class Core(nn.Module):
    """Base class: subclasses set `d_out` and implement `forward(x_tilde, batch)`."""

    d_out: int

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> torch.Tensor:
        raise NotImplementedError


class SlotHistory(nn.Module):
    """Per-agent read of its slot's raw 4 s history (the control for HRM's `history=True`).

    Same slot summaries as `HRMCore._slot_history`: each observed frame gives one vector per
    `agent_type` slot (in-possession team, out-of-possession team, ball), the masked mean over
    that slot's tracked agents of MLP(x_obs[:, t]) + a frame embedding. Each agent then attends
    over its own slot's 20 frames with a query from its x̃. The ball is alone in its slot, so it
    reads its own path, as HRM's ball/context slot does. Mean pooling keeps agent-order
    equivariance, and untracked agents never enter the mean.
    """

    def __init__(self, d: int = 128, n_features: int = 9, t_obs: int = 20):
        super().__init__()
        self.d = d
        self.hist_in = nn.Sequential(nn.Linear(n_features, d, bias=False), nn.SiLU(),
                                     nn.Linear(d, d, bias=False))
        self.hist_time = nn.Parameter(torch.randn(t_obs, d) * 0.02)
        self.hist_query = nn.Linear(d, d, bias=False)
        self.hist_key = nn.Linear(d, d, bias=False)
        self.hist_value = nn.Linear(d, d, bias=False)

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> torch.Tensor:
        """x_tilde (B,N,d) -> read (B,N,d)."""
        slot = nn.functional.one_hot(batch["agent_type"], 3).to(x_tilde.dtype)           # (B,N,3)
        x, m = batch["x_obs"], batch["mask_obs"].to(x_tilde.dtype)                        # (B,T,N,F), (B,T,N)
        h = self.hist_in(x) + self.hist_time[: x.shape[1], None, :]                      # (B,T,N,d)
        w = m.unsqueeze(-1) * slot.unsqueeze(1)                                          # (B,T,N,3)
        count = w.sum(2)                                                                 # (B,T,3)
        hist = torch.matmul(w.transpose(2, 3), h) / count.clamp(min=1).unsqueeze(-1)   # (B,T,3,d)
        hist = hist.transpose(1, 2).contiguous()                                         # (B,3,T,d)
        valid = (count > 0).transpose(1, 2)                                              # (B,3,T)
        keys = torch.matmul(slot, self.hist_key(hist).flatten(2)).unflatten(2, hist.shape[2:])    # (B,N,T,d)
        values = torch.matmul(slot, self.hist_value(hist).flatten(2)).unflatten(2, hist.shape[2:])
        agent_valid = torch.matmul(slot, valid.to(x_tilde.dtype)) > 0                    # (B,N,T)
        q = self.hist_query(x_tilde).unsqueeze(2)                                        # (B,N,1,d)
        scores = (q * keys).sum(-1) / self.d ** 0.5                                      # (B,N,T)
        attn = torch.softmax(scores.masked_fill(~agent_valid, -1e9), dim=-1) * agent_valid.to(scores.dtype)
        return torch.matmul(attn.unsqueeze(2), values).squeeze(2)                        # (B,N,d)


class IdentityCore(Core):
    """No reasoning core: the decoder reads the encoder output directly (baseline B3).

    `history=True` (control for HRM's history option, not in the proposal): z = x̃ + a read of
    the agent's slot history (`SlotHistory`), zeroed for agents never tracked.
    """

    def __init__(self, d: int = 128, history: bool = False):
        super().__init__()
        self.d_out = d
        self.history = SlotHistory(d) if history else None

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> torch.Tensor:
        if self.history is None:
            return x_tilde
        seen = batch["mask_obs"].any(dim=1).unsqueeze(-1).to(x_tilde.dtype)
        return (x_tilde + self.history(x_tilde, batch)) * seen


class LSTMCell(nn.Module):
    """Standard LSTM cell written out by hand (same equations as `nn.LSTMCell`).

    Hand-written because `nn.GRUCell` returned NaN on the MPS backend (see plan.md); this keeps
    the baseline safe from the same class of bug.
    """

    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.x = nn.Linear(d_in, 4 * d)
        self.h = nn.Linear(d, 4 * d, bias=False)

    def forward(self, x, state):
        h, c = state
        i, f, g, o = (self.x(x) + self.h(h)).chunk(4, dim=-1)
        c = torch.sigmoid(f + 1.0) * c + torch.sigmoid(i) * torch.tanh(g)   # +1: forget gate starts open
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class LSTMCore(Core):
    """LSTM baseline: a 2-layer LSTM run independently per agent for `t_pred` steps.

    The input at every step is the agent's encoder vector x̃ plus a learned step embedding (step
    index, not agent identity), so the LSTM can unroll a different state per forecast step. Its
    final top-layer hidden state is the per-agent output z that the shared decoder reads. It sees
    only its own agent's x̃: no message passing, no context, no team states.

    Agents that were never tracked in the window get z = 0.
    """

    def __init__(self, d: int = 128, n_layers: int = 2, t_pred: int = 20):
        super().__init__()
        self.d_out, self.d, self.t_pred = d, d, t_pred
        self.step_emb = nn.Parameter(torch.zeros(t_pred, d))
        nn.init.normal_(self.step_emb, std=0.02)
        self.cells = nn.ModuleList(LSTMCell(d, d) for _ in range(n_layers))

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> torch.Tensor:
        B, N, d = x_tilde.shape
        flat = x_tilde.reshape(B * N, d)
        states = [(flat.new_zeros(B * N, d), flat.new_zeros(B * N, d)) for _ in self.cells]
        for t in range(self.t_pred):
            inp = flat + self.step_emb[t]
            for k, cell in enumerate(self.cells):
                states[k] = cell(inp, states[k])
                inp = states[k][0]
        seen = batch["mask_obs"].any(dim=1).unsqueeze(-1).to(x_tilde.dtype)       # (B,N,1)
        return inp.view(B, N, d) * seen


# --------------------------------------------------------------------------------------------
# HRM core (proposal §4): fast per-agent states z_L, slow team/context states z_H.

class RMSNorm(nn.Module):
    """RMS normalisation with a learned gain (torch 2.1 has no nn.RMSNorm)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, expansion: float = 8 / 3):
        super().__init__()
        h = int(round(d * expansion / 8)) * 8
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


class HRMBlock(nn.Module):
    """Post-norm Transformer block, no biases: x = norm(x + attn(x)); x = norm(x + swiglu(x)).

    `attn_bias` (B, heads, N, N) is added to the attention logits; `key_mask` (B, N) bool drops keys.
    """

    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.heads, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = SwiGLU(d)
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)

    def forward(self, x, key_mask=None, attn_bias=None):
        B, N, d = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)  # (B,H,N,dh)
        s = torch.matmul(q, k.transpose(-1, -2)) / self.dh ** 0.5                         # (B,H,N,N)
        if attn_bias is not None:
            s = s + attn_bias
        if key_mask is not None:
            s = s.masked_fill(~key_mask[:, None, None, :], -1e9)
        o = torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2).reshape(B, N, d)
        x = self.norm1(x + self.out(o))
        return self.norm2(x + self.ff(x))


class HRMCore(Core):
    """Hierarchical reasoning core.

    z_L (B, N, d): one state per agent, updated every step by f_L (attention over agents that
    reads the last observed step's edge features). z_H (B, 3, d): one state per slot of
    `agent_type` (0 in-possession team, 1 out-of-possession team, 2 context, paired with the
    ball), updated every T steps by f_H from attention-pooled agent states P(z_L) and the
    match context c. B(z_H) gives each agent its slot's vector.

    One segment is N_c * T low-level steps. M segments run in sequence, each starting from the
    previous segment's detached state, and each returns z = (z_L + B(z_H)) for deep supervision.
    Agents never tracked in the window get z = 0 and are masked from attention and pooling.

    Refinement options (proposal §4 and ablation A2):
    - `one_step_grad=True`: HRM's one-step gradient approximation. Within each segment every
      update except the last f_L and the last f_H runs without gradient, so backprop only goes
      through the final step (plus the inputs x̃, edge bias and c it reads); the learned initial
      states z_L0, z_H0 then get no gradient, as in HRM's fixed initial states. Default False =
      full backprop through all N_c * T steps.
    - `n_segments_eval`: segments to run in eval mode (`model.eval()`), default = `n_segments`.
      Set it higher than `n_segments` to test more refinement at test time than in training (A2).

    History option (not in the proposal; tests the "single-vector bottleneck" in findings.md):
    - `history=True`: each high-level slot also reads its own 4 s history straight from the raw
      input `x_obs`. Every observed frame t gives one vector per slot, the masked mean over that
      slot's tracked agents of MLP(x_obs[:, t]) + a learned frame embedding (so in-possession
      team, out-of-possession team, ball). Before each f_H update, z_H attends over its slot's
      20 frames and adds the result to f_H's input. Mean pooling keeps agent-order equivariance,
      and untracked agents never enter the mean.
    """

    def __init__(self, d: int = 128, heads: int = 4, n_cycles: int = 2, t_steps: int = 4,
                 n_segments: int = 4, n_events: int = 9, d_emb: int = 16,
                 one_step_grad: bool = False, n_segments_eval: int | None = None,
                 history: bool = False, n_features: int = 9, t_obs: int = 20):
        super().__init__()
        from .encoder import EDGE_SCALE

        self.d_out, self.d = d, d
        self.n_cycles, self.t_steps, self.n_segments = n_cycles, t_steps, n_segments
        self.one_step_grad = one_step_grad
        self.n_segments_eval = n_segments_eval or n_segments
        self.f_L, self.f_H = HRMBlock(d, heads), HRMBlock(d, heads)
        self.edge_bias = nn.Linear(4, heads, bias=False)
        self.register_buffer("edge_scale", torch.tensor(EDGE_SCALE), persistent=False)
        self.pool_query = nn.Parameter(torch.randn(3, d) * 0.02)
        self.pool_key = nn.Linear(d, d, bias=False)
        self.pool_value = nn.Linear(d, d, bias=False)
        self.event_emb = nn.Embedding(n_events, d_emb)
        self.event_by_emb = nn.Embedding(3, d_emb)
        self.context_mlp = nn.Sequential(nn.Linear(3 + 2 * d_emb, d, bias=False), nn.SiLU(),
                                         nn.Linear(d, d, bias=False))
        self.z_L0 = nn.Parameter(torch.randn(d) * 0.02)
        self.z_H0 = nn.Parameter(torch.randn(3, d) * 0.02)
        self.history = history
        if history:
            self.hist_in = nn.Sequential(nn.Linear(n_features, d, bias=False), nn.SiLU(),
                                         nn.Linear(d, d, bias=False))
            self.hist_time = nn.Parameter(torch.randn(t_obs, d) * 0.02)
            self.hist_query = nn.Linear(d, d, bias=False)
            self.hist_key = nn.Linear(d, d, bias=False)
            self.hist_value = nn.Linear(d, d, bias=False)

    def _slot_history(self, batch, slot):
        """(B,3,T,d) per-frame slot summaries and (B,3,T) bool: frame has a tracked agent in slot."""
        x, m = batch["x_obs"], batch["mask_obs"].to(slot.dtype)                         # (B,T,N,F), (B,T,N)
        h = self.hist_in(x) + self.hist_time[: x.shape[1], None, :]                     # (B,T,N,d)
        w = m.unsqueeze(-1) * slot.unsqueeze(1)                                         # (B,T,N,3)
        count = w.sum(2)                                                                # (B,T,3)
        hist = torch.matmul(w.transpose(2, 3), h) / count.clamp(min=1).unsqueeze(-1)  # (B,T,3,d)
        return hist.transpose(1, 2).contiguous(), (count > 0).transpose(1, 2)           # matmul, not einsum: MPS

    def _read_history(self, z_H, hist, valid):
        """z_H (B,3,d) attends over its own slot's frames: (B,3,d)."""
        q = self.hist_query(z_H.contiguous()).unsqueeze(2)    # (B,3,1,d); MPS crashes on an expanded z_H
        scores = (q * self.hist_key(hist)).sum(-1) / self.d ** 0.5                      # (B,3,T)
        attn = torch.softmax(scores.masked_fill(~valid, -1e9), dim=-1) * valid.to(scores.dtype)
        return torch.matmul(attn.unsqueeze(2), self.hist_value(hist)).squeeze(2)

    def _pool(self, z_L, slot, seen):
        """P(z_L): (B,N,d) -> (B,3,d), attention-pooled over the agents of each slot."""
        scores = torch.einsum("kd,bnd->bkn", self.pool_query, self.pool_key(z_L)) / self.d ** 0.5
        valid = (slot.transpose(1, 2) > 0) & seen.unsqueeze(1)                             # (B,3,N)
        attn = torch.softmax(scores.masked_fill(~valid, -1e9), dim=-1) * valid.to(scores.dtype)
        return torch.matmul(attn, self.pool_value(z_L))

    def forward(self, x_tilde: torch.Tensor, batch: dict) -> list:
        from htf.data import edge_features

        B, N, d = x_tilde.shape
        seen = batch["mask_obs"].any(dim=1)                                                # (B,N)
        seen_f = seen.unsqueeze(-1).to(x_tilde.dtype)
        slot = nn.functional.one_hot(batch["agent_type"], 3).to(x_tilde.dtype)            # (B,N,3)
        e = edge_features(batch["obs_pos"][:, -1], batch["team"], batch["mask_obs"][:, -1]) / self.edge_scale
        attn_bias = self.edge_bias(e).permute(0, 3, 1, 2)                                  # (B,H,N,N)
        c = self.context_mlp(torch.cat([batch["context"], self.event_emb(batch["last_event"]),
                                        self.event_by_emb(batch["last_event_by"])], dim=-1))
        c = c.unsqueeze(1)                                                                 # (B,1,d)

        if self.history:
            hist, hist_valid = self._slot_history(batch, slot)

        z_L = self.z_L0.expand(B, N, d)
        z_H = self.z_H0.expand(B, 3, d)
        outputs = []
        n_steps = self.n_cycles * self.t_steps
        n_segments = self.n_segments if self.training else self.n_segments_eval
        for _ in range(n_segments):
            for i in range(1, n_steps + 1):
                # one-step gradient: only the final f_L and f_H of the segment are differentiated
                with torch.set_grad_enabled(torch.is_grad_enabled() and (not self.one_step_grad or i == n_steps)):
                    z_L = self.f_L(z_L + torch.matmul(slot, z_H) + x_tilde, key_mask=seen, attn_bias=attn_bias)
                    if i % self.t_steps == 0:
                        read = self._read_history(z_H, hist, hist_valid) if self.history else 0
                        z_H = self.f_H(z_H + self._pool(z_L, slot, seen) + c + read)
            outputs.append((z_L + torch.matmul(slot, z_H)) * seen_f)
            z_L, z_H = z_L.detach(), z_H.detach()
        return outputs
