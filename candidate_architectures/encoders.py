"""Space-time encoder (model `st`): replaces the per-frame GAT + GRU of `GraphEncoder`.

Each block attends over time within an agent, then over agents within a frame (with an
edge-feature bias). A final attention read over the agent's tracked steps gives x̃ (B,N,d), so
the core interface is unchanged. Same inputs as `GraphEncoder`.
"""

from __future__ import annotations

import torch
from torch import nn

from htf.data import NODE_FEATURES, ROLES, T_OBS, edge_features
from htf.models.cores import HRMBlock
from htf.models.encoder import EDGE_SCALE, N_AGENT_TYPES


class SpaceTimeEncoder(nn.Module):
    def __init__(self, d: int = 128, n_blocks: int = 2, heads: int = 4, d_emb: int = 8, d_edge: int = 32,
                 n_node_features: int = len(NODE_FEATURES), n_roles: int = len(ROLES)):
        super().__init__()
        self.d = d
        self.type_emb = nn.Embedding(N_AGENT_TYPES, d_emb)
        self.role_emb = nn.Embedding(n_roles, d_emb)
        self.node_in = nn.Sequential(nn.Linear(n_node_features + 2 * d_emb, d), nn.GELU(), nn.Linear(d, d))
        self.time_emb = nn.Parameter(torch.randn(T_OBS, d) * 0.02)
        self.edge_bias = nn.Sequential(nn.Linear(4, d_edge), nn.GELU(), nn.Linear(d_edge, heads))
        self.register_buffer("edge_scale", torch.tensor(EDGE_SCALE), persistent=False)
        self.temporal = nn.ModuleList(HRMBlock(d, heads) for _ in range(n_blocks))
        self.spatial = nn.ModuleList(HRMBlock(d, heads) for _ in range(n_blocks))
        self.query, self.key, self.value = (nn.Linear(d, d, bias=False) for _ in range(3))

    def forward(self, batch: dict) -> torch.Tensor:
        x, mask = batch["x_obs"], batch["mask_obs"]                                        # (B,T,N,F), (B,T,N)
        B, T, N, _ = x.shape
        emb = torch.cat([self.type_emb(batch["agent_type"]), self.role_emb(batch["role"])], dim=-1)
        h = self.node_in(torch.cat([x, emb.unsqueeze(1).expand(B, T, N, -1)], dim=-1))
        m_s = mask.reshape(B * T, N)                                                       # frames
        m_t = mask.transpose(1, 2).reshape(B * N, T)                                       # agent tracks
        m_f, seen = mask.unsqueeze(-1).to(h.dtype), mask.any(1).unsqueeze(-1).to(h.dtype)
        h = (h + self.time_emb[:T].unsqueeze(1)) * m_f

        team = batch["team"].unsqueeze(1).expand(B, T, N).reshape(B * T, N)
        e = edge_features(batch["obs_pos"].reshape(B * T, N, 2), team, m_s) / self.edge_scale
        bias = self.edge_bias(e).permute(0, 3, 1, 2)                                       # (B*T,H,N,N)

        for temporal, spatial in zip(self.temporal, self.spatial):
            a = h.transpose(1, 2).reshape(B * N, T, self.d)
            h = temporal(a, key_mask=m_t).reshape(B, N, T, self.d).transpose(1, 2) * m_f
            s = h.reshape(B * T, N, self.d)
            h = spatial(s, key_mask=m_s, attn_bias=bias).reshape(B, T, N, self.d) * m_f

        a = h.transpose(1, 2).reshape(B * N, T, self.d)
        last = a[:, -1]                                                                    # zero if untracked then
        scores = (self.query(last).unsqueeze(1) * self.key(a)).sum(-1) / self.d ** 0.5     # (B*N,T)
        attn = torch.softmax(scores.masked_fill(~m_t, -1e9), dim=-1) * m_t.to(h.dtype)
        read = torch.matmul(attn.unsqueeze(1), self.value(a)).squeeze(1)
        return (last + read).reshape(B, N, self.d) * seen
