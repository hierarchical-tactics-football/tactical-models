"""HRM core with separately sized high- and low-level modules (architecture search only).

A temporary copy of `htf.models.cores.HRMCore` with more size knobs. If the search finds a
better size, fold these options into the original; until then the original stays untouched.

    core = ResizedHRMCore(d=128)                       # identical to HRMCore(d=128)
    core = ResizedHRMCore(d=128, d_H=256, L_blocks=2, H_heads=8, L_expansion=4)

Knobs beyond HRMCore's:
- `d_H`: width of the high-level states z_H (HRMCore: d_H = d). z_L keeps width d because it
  adds x̃. When d_H != d, `to_L` maps z_H to width d for B(z_H); pooling P(z_L), the context c
  and the history read are produced directly at width d_H.
- `L_blocks`, `H_blocks`: Transformer blocks per f_L / f_H update (HRMCore: 1 each).
- `L_heads`, `H_heads`: attention heads per module (HRMCore: `heads` for both).
- `L_expansion`, `H_expansion`: SwiGLU hidden width / model width (HRMCore: 8/3).

With every knob at its default, the module computes exactly what HRMCore computes.
`from_hrm_state_dict` loads an HRMCore checkpoint (the only key change: f_L.* -> f_L.0.*).
"""

from __future__ import annotations

import torch
from torch import nn

from htf.models.cores import Core, RMSNorm, SwiGLU


class Block(nn.Module):
    """`HRMBlock` with a configurable SwiGLU expansion (same parameter names)."""

    def __init__(self, d: int, heads: int = 4, expansion: float = 8 / 3):
        super().__init__()
        if d % heads:
            raise ValueError(f"width {d} is not divisible by {heads} heads")
        self.heads, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = SwiGLU(d, expansion)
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


class BlockStack(nn.ModuleList):
    """`n` blocks applied in sequence; each reads the same key mask and attention bias."""

    def __init__(self, n: int, d: int, heads: int, expansion: float):
        super().__init__(Block(d, heads, expansion) for _ in range(n))

    def forward(self, x, key_mask=None, attn_bias=None):
        for block in self:
            x = block(x, key_mask=key_mask, attn_bias=attn_bias)
        return x


class ResizedHRMCore(Core):
    """See the module docstring; behaviour otherwise as `htf.models.cores.HRMCore`."""

    def __init__(self, d: int = 128, d_H: int | None = None,
                 L_blocks: int = 1, H_blocks: int = 1, L_heads: int = 4, H_heads: int = 4,
                 L_expansion: float = 8 / 3, H_expansion: float = 8 / 3,
                 n_cycles: int = 2, t_steps: int = 4, n_segments: int = 4,
                 n_events: int = 9, d_emb: int = 16,
                 one_step_grad: bool = False, n_segments_eval: int | None = None,
                 history: bool = False, n_features: int = 9, t_obs: int = 20):
        super().__init__()
        from htf.models.encoder import EDGE_SCALE

        d_H = d_H or d
        self.d_out, self.d, self.d_H = d, d, d_H
        self.n_cycles, self.t_steps, self.n_segments = n_cycles, t_steps, n_segments
        self.one_step_grad = one_step_grad
        self.n_segments_eval = n_segments_eval or n_segments
        self.f_L = BlockStack(L_blocks, d, L_heads, L_expansion)
        self.f_H = BlockStack(H_blocks, d_H, H_heads, H_expansion)
        self.to_L = nn.Identity() if d_H == d else nn.Linear(d_H, d, bias=False)
        self.edge_bias = nn.Linear(4, L_heads, bias=False)
        self.register_buffer("edge_scale", torch.tensor(EDGE_SCALE), persistent=False)
        self.pool_query = nn.Parameter(torch.randn(3, d) * 0.02)
        self.pool_key = nn.Linear(d, d, bias=False)
        self.pool_value = nn.Linear(d, d_H, bias=False)
        self.event_emb = nn.Embedding(n_events, d_emb)
        self.event_by_emb = nn.Embedding(3, d_emb)
        self.context_mlp = nn.Sequential(nn.Linear(3 + 2 * d_emb, d_H, bias=False), nn.SiLU(),
                                         nn.Linear(d_H, d_H, bias=False))
        self.z_L0 = nn.Parameter(torch.randn(d) * 0.02)
        self.z_H0 = nn.Parameter(torch.randn(3, d_H) * 0.02)
        self.history = history
        if history:
            self.hist_in = nn.Sequential(nn.Linear(n_features, d_H, bias=False), nn.SiLU(),
                                         nn.Linear(d_H, d_H, bias=False))
            self.hist_time = nn.Parameter(torch.randn(t_obs, d_H) * 0.02)
            self.hist_query = nn.Linear(d_H, d_H, bias=False)
            self.hist_key = nn.Linear(d_H, d_H, bias=False)
            self.hist_value = nn.Linear(d_H, d_H, bias=False)

    @staticmethod
    def from_hrm_state_dict(state: dict, prefix: str = "") -> dict:
        """Rename an HRMCore state dict for a default-sized ResizedHRMCore (f_L.x -> f_L.0.x)."""
        out = {}
        for key, value in state.items():
            for module in ("f_L", "f_H"):
                head = f"{prefix}{module}."
                if key.startswith(head):
                    key = f"{head}0.{key[len(head):]}"
            out[key] = value
        return out

    def _slot_history(self, batch, slot):
        """(B,3,T,d_H) per-frame slot summaries and (B,3,T) bool: frame has a tracked agent in slot."""
        x, m = batch["x_obs"], batch["mask_obs"].to(slot.dtype)                         # (B,T,N,F), (B,T,N)
        h = self.hist_in(x) + self.hist_time[: x.shape[1], None, :]                     # (B,T,N,d_H)
        w = m.unsqueeze(-1) * slot.unsqueeze(1)                                         # (B,T,N,3)
        count = w.sum(2)                                                                # (B,T,3)
        hist = torch.matmul(w.transpose(2, 3), h) / count.clamp(min=1).unsqueeze(-1)  # (B,T,3,d_H)
        return hist.transpose(1, 2).contiguous(), (count > 0).transpose(1, 2)           # matmul, not einsum: MPS

    def _read_history(self, z_H, hist, valid):
        """z_H (B,3,d_H) attends over its own slot's frames: (B,3,d_H)."""
        q = self.hist_query(z_H.contiguous()).unsqueeze(2)    # (B,3,1,d_H); MPS crashes on an expanded z_H
        scores = (q * self.hist_key(hist)).sum(-1) / self.d_H ** 0.5                    # (B,3,T)
        attn = torch.softmax(scores.masked_fill(~valid, -1e9), dim=-1) * valid.to(scores.dtype)
        return torch.matmul(attn.unsqueeze(2), self.hist_value(hist)).squeeze(2)

    def _pool(self, z_L, slot, seen):
        """P(z_L): (B,N,d) -> (B,3,d_H), attention-pooled over the agents of each slot."""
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
        attn_bias = self.edge_bias(e).permute(0, 3, 1, 2)                                  # (B,H_L,N,N)
        c = self.context_mlp(torch.cat([batch["context"], self.event_emb(batch["last_event"]),
                                        self.event_by_emb(batch["last_event_by"])], dim=-1))
        c = c.unsqueeze(1)                                                                 # (B,1,d_H)

        if self.history:
            hist, hist_valid = self._slot_history(batch, slot)

        z_L = self.z_L0.expand(B, N, d)
        z_H = self.z_H0.expand(B, 3, self.d_H)
        outputs = []
        n_steps = self.n_cycles * self.t_steps
        n_segments = self.n_segments if self.training else self.n_segments_eval
        for _ in range(n_segments):
            for i in range(1, n_steps + 1):
                # one-step gradient: only the final f_L and f_H of the segment are differentiated
                with torch.set_grad_enabled(torch.is_grad_enabled() and (not self.one_step_grad or i == n_steps)):
                    z_L = self.f_L(z_L + torch.matmul(slot, self.to_L(z_H)) + x_tilde,
                                   key_mask=seen, attn_bias=attn_bias)
                    if i % self.t_steps == 0:
                        read = self._read_history(z_H, hist, hist_valid) if self.history else 0
                        z_H = self.f_H(z_H + self._pool(z_L, slot, seen) + c + read)
            outputs.append((z_L + torch.matmul(slot, self.to_L(z_H))) * seen_f)
            z_L, z_H = z_L.detach(), z_H.detach()
        return outputs
