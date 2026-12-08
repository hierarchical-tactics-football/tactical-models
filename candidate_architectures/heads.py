"""Output heads: z (B,N,d) -> forecast positions (B,20,N,2) in metres."""

from __future__ import annotations

import torch
from torch import nn

from htf.data import T_PRED, edge_features
from htf.metrics import BALL_TYPE
from htf.models.decoder import Decoder
from htf.models.encoder import EDGE_SCALE, GraphAttentionLayer, GRUCell


class MLPHead(nn.Module):
    """The shared `Decoder`, optionally on top of an anchor displacement (B,20,N,2)."""

    def __init__(self, d_in: int, d: int = 128):
        super().__init__()
        self.decoder = Decoder(d_in=d_in, d_hidden=d)

    def zero_init(self):
        nn.init.zeros_(self.decoder.mlp[-1].weight)
        nn.init.zeros_(self.decoder.mlp[-1].bias)

    def forward(self, z, batch, anchor=None):
        pos = batch["last_pos"].unsqueeze(1) + self.decoder(z).cumsum(dim=1)
        return pos if anchor is None else pos + anchor


class RolloutHead(nn.Module):
    """Decodes `n_chunks` chunks; agents exchange messages at their predicted positions in between.

    After each chunk the edges are rebuilt from the predicted positions (detached), one attention
    layer passes messages, and a GRU updates each agent's state.
    """

    def __init__(self, d: int = 128, n_chunks: int = 4, t_pred: int = T_PRED, d_pair: int = 64):
        super().__init__()
        assert t_pred % n_chunks == 0
        self.n_chunks, self.k = n_chunks, t_pred // n_chunks
        self.chunk_emb = nn.Parameter(torch.randn(n_chunks, d) * 0.02)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.k * 2))
        self.step_in = nn.Linear(self.k * 2, d)
        self.layer = GraphAttentionLayer(d, d_pair)
        self.gru = GRUCell(d, d)
        self.register_buffer("edge_scale", torch.tensor(EDGE_SCALE), persistent=False)

    def zero_init(self):
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, batch, anchor=None):
        B, N, d = z.shape
        seen = batch["mask_obs"].any(dim=1)                                                # (B,N)
        s, start, chunks = z, batch["last_pos"], []
        for c in range(self.n_chunks):
            steps = self.out(s + self.chunk_emb[c]).view(B, N, self.k, 2).transpose(1, 2)  # (B,k,N,2)
            if anchor is not None:
                a = anchor[:, c * self.k:(c + 1) * self.k]
                prev = anchor[:, c * self.k - 1:c * self.k] if c else torch.zeros_like(a[:, :1])
                steps = steps + a - torch.cat([prev, a[:, :-1]], dim=1)
            pos = start.unsqueeze(1) + steps.cumsum(dim=1)
            chunks.append(pos)
            start = pos[:, -1]
            if c + 1 < self.n_chunks:
                e = edge_features(start.detach(), batch["team"], seen) / self.edge_scale
                h = s + self.step_in(steps.transpose(1, 2).reshape(B, N, self.k * 2))
                msg = self.layer(h * seen.unsqueeze(-1).to(h.dtype), e, seen)
                s = self.gru(msg.reshape(B * N, d), s.reshape(B * N, d)).view(B, N, d)
        return torch.cat(chunks, dim=1)


class BallPointer(nn.Module):
    """Replaces the ball's forecast by a soft choice between "with player n" and "free".

    ball_t = sum_n p_{t,n} candidate_{t,n} + offset_t. The candidates are the players' forecasts
    (detached, so ball errors don't move players) and the ball's own forecast. Scores come from
    attention between the ball's and each agent's z, minus a learned multiple of the candidate's
    distance to the ball's own forecast. Player forecasts pass through unchanged.
    """

    def __init__(self, d: int = 128, d_key: int = 32, t_pred: int = T_PRED):
        super().__init__()
        self.t_pred, self.d_key = t_pred, d_key
        self.query = nn.Linear(d, t_pred * d_key)
        self.key = nn.Linear(d, d_key)
        self.free_bias = nn.Parameter(torch.full((t_pred,), 3.0))    # start close to the free forecast
        self.dist_weight = nn.Parameter(torch.zeros(t_pred))         # softplus(0) = 0.69 per 10 m
        self.offset = nn.Linear(d, t_pred * 2)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, pos, z, batch):
        B, T, N, _ = pos.shape
        is_ball = batch["agent_type"] == BALL_TYPE                                         # (B,N), one per window
        b = is_ball.to(pos.dtype)
        seen = batch["mask_obs"].any(dim=1)
        z_ball = torch.matmul(b.unsqueeze(1), z).squeeze(1)                                # (B,d)
        free = torch.matmul(pos.permute(0, 1, 3, 2), b.view(B, 1, N, 1)).squeeze(-1)       # (B,T,2)
        ball_col = b.view(B, 1, N, 1)
        cand = pos.detach() * (1 - ball_col) + pos * ball_col
        score = torch.matmul(self.query(z_ball).view(B, T, self.d_key), self.key(z).transpose(1, 2))
        score = score / self.d_key ** 0.5                                                  # (B,T,N)
        dist = torch.linalg.norm(cand.detach() - free.detach().unsqueeze(2), dim=-1) / 10.0
        score = score - nn.functional.softplus(self.dist_weight).view(1, T, 1) * dist
        score = score + self.free_bias.view(1, T, 1) * b.unsqueeze(1)
        p = torch.softmax(score.masked_fill(~seen.unsqueeze(1), -1e9), dim=-1)             # (B,T,N)
        ball = torch.matmul(p.unsqueeze(2), cand).squeeze(2) + self.offset(z_ball).view(B, T, 2)
        return pos * (1 - ball_col) + ball.unsqueeze(2) * ball_col
