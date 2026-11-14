"""Shared graph encoder: per-frame message passing over agents, then a GRU over time.

    enc = GraphEncoder()             # d = 128
    x_tilde = enc(batch)             # (B, 23, 128), zero for agents never tracked

Per observed step the agents form a fully connected graph. Node features are `x_obs[:, t]` plus
learned embeddings of `agent_type` and `role`; edge features come from the loader's
`edge_features` ([dx, dy, distance, same team]), scaled from metres to roughly unit range. There
are no slot or identity embeddings, so the encoder is equivariant to agent order.
"""

from __future__ import annotations

import torch
from torch import nn

from htf.data import EVENT_TYPES, NODE_FEATURES, ROLES, edge_features  # noqa: F401

N_AGENT_TYPES = 3                      # in possession, out of possession, ball
EDGE_SCALE = (52.5, 34.0, 52.5, 1.0)   # dx, dy, distance in metres; same-team flag


class GraphAttentionLayer(nn.Module):
    """One round of attention-weighted messages MLP([h_n, h_m, e_nm]) from every m to n.

    Two things keep the pairwise (N, N, .) tensors small. The first MLP layer is applied as three
    linear maps that are summed, which equals one linear map on the concatenation. The MLP's
    output layer is applied after the attention-weighted sum, which equals applying it to each
    message first because it is linear. Pairwise tensors have width `d_pair`, not 3d.
    """

    def __init__(self, d: int, d_pair: int = 64, d_edge: int = 4, dropout: float = 0.0):
        super().__init__()
        self.recv = nn.Linear(d, d_pair)
        self.send = nn.Linear(d, d_pair, bias=False)
        self.edge = nn.Linear(d_edge, d_pair, bias=False)
        self.act = nn.GELU()
        self.score = nn.Linear(d_pair, 1)
        self.msg = nn.Linear(d_pair, d)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.norm2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, e: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """h (G, N, d), e (G, N, N, d_edge) with e[g, n, m] the edge n -> m, mask (G, N) bool."""
        senders = mask.unsqueeze(1)                                                          # (G,1,N)
        u = self.act(self.recv(h).unsqueeze(2) + self.send(h).unsqueeze(1) + self.edge(e))   # (G,N,N,d_pair)
        score = self.score(u).squeeze(-1).masked_fill(~senders, -1e9)                        # drop missing senders
        attn = torch.softmax(score, dim=-1) * senders.to(score.dtype)                        # (G,N,N)
        agg = self.msg(torch.matmul(attn.unsqueeze(2), u).squeeze(2))                        # (G,N,d)
        h = self.norm1(h + self.drop(agg))
        h = self.norm2(h + self.drop(self.ff(h)))
        return h * mask.unsqueeze(-1).to(h.dtype)                                            # missing receivers stay zero


class GRUCell(nn.Module):
    """Standard GRU cell written out by hand.

    Same equations and parameter count as `nn.GRUCell`, which returns NaN on the MPS backend
    (seen with torch 2.1.1 on this data) while the CPU result is finite.
    """

    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.x = nn.Linear(d_in, 3 * d)
        self.h = nn.Linear(d, 3 * d)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        xr, xz, xn = self.x(x).chunk(3, dim=-1)
        hr, hz, hn = self.h(h).chunk(3, dim=-1)
        r, z = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)
        return (1 - z) * n + z * h


class GraphEncoder(nn.Module):
    def __init__(self, d: int = 128, n_layers: int = 2, d_pair: int = 64, d_emb: int = 8, dropout: float = 0.0,
                 n_node_features: int = len(NODE_FEATURES), n_roles: int = len(ROLES)):
        super().__init__()
        self.d = d
        self.type_emb = nn.Embedding(N_AGENT_TYPES, d_emb)
        self.role_emb = nn.Embedding(n_roles, d_emb)
        self.node_in = nn.Sequential(nn.Linear(n_node_features + 2 * d_emb, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList(GraphAttentionLayer(d, d_pair, dropout=dropout) for _ in range(n_layers))
        self.gru = GRUCell(d, d)
        self.register_buffer("edge_scale", torch.tensor(EDGE_SCALE), persistent=False)

    def forward(self, batch: dict) -> torch.Tensor:
        x, mask = batch["x_obs"], batch["mask_obs"]                       # (B,T,N,F), (B,T,N)
        B, T, N, _ = x.shape
        emb = torch.cat([self.type_emb(batch["agent_type"]), self.role_emb(batch["role"])], dim=-1)
        h = self.node_in(torch.cat([x, emb.unsqueeze(1).expand(B, T, N, -1)], dim=-1))

        # One graph per (window, step). Flatten before building edges: tensors stay at most 4-D,
        # which the MPS backend needs for its reductions.
        h, m = h.flatten(0, 1), mask.flatten(0, 1)                        # (G,N,d), (G,N) with G = B*T
        team = batch["team"].unsqueeze(1).expand(B, T, N).flatten(0, 1)
        e = edge_features(batch["obs_pos"].flatten(0, 1), team, m) / self.edge_scale   # (G,N,N,4)
        h = h * m.unsqueeze(-1).to(h.dtype)
        for layer in self.layers:
            h = layer(h, e, m)
        h = h.view(B, T, N, self.d)

        # GRU shared across agents. A step where the agent is not tracked leaves its state unchanged.
        state = h.new_zeros(B * N, self.d)
        for t in range(T):
            new = self.gru(h[:, t].reshape(B * N, self.d), state)
            state = torch.where(mask[:, t].reshape(B * N, 1), new, state)
        return state.view(B, N, self.d)
