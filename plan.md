# tactical-models: plan and status

Milestones from the proposal's work plan (Table 3), mapped to this repo. The data side is done and validated; see `../data-pipeline/plan.md`. Hyperparameters below are the proposal's (§4).

**Status (2026-11-13):** repo scaffolded (`htf/data.py` loads the data from data-pipeline). No model code yet.

## Week 2 (Nov 10–16) — graph encoder + B3 (Rayyan)
- [ ] Package layout under `htf/` (e.g. `models/`, `train.py`, `metrics.py`); decide in the first session and record it here.
- [ ] Metrics: masked ADE/FDE in metres at 1/2/3/4 s, split by player/ball and transition/settled.
- [ ] B2 constant velocity reproduced through these metrics (should give players 0.86 / 2.54 / 7.17 m at 1 / 2 / 4 s on DFL overall).
- [ ] Graph encoder: per-frame fully connected graph, node features `x_obs[:, t]` + `agent_type` and `role` embeddings, edges from `edge_features` (scale the metres down), 2 GAT-style layers with messages `MLP([h_n, h_m, e_nm])`, then a GRU shared across agents over 20 steps → `x̃ (B,23,128)`.
- [ ] Decoder: MLP per agent → 20 displacements, cumsum + `last_pos`.
- [ ] B3 = encoder + decoder. Overfit one batch, then train on `train`, early-stop on `val`.
- [ ] Interface for the HRM core: B3's encoder output `x̃` and decoder input are the plug points for Inayah's core.

## Week 2–3 — HRM core (Inayah) and baselines
- [ ] B1 plain LSTM encoder–decoder (Yash).
- [ ] HRM core: `z_L (B,23,d)`, `z_H (B,3,d)` (two teams + context), N_c = 2 cycles × T = 4 steps, M = 4 supervised segments, RMSNorm post-norm, GLU, no biases.
- [ ] Full model, 3 seeds; B4 compute-matched non-recurrent stack (Jaejo).

## Week 3–4 — carry-over and ablations (Jaejo)
- [ ] Carry-over training with `carry_over_batches` (consider `mirror=False`).
- [ ] A1 no hierarchy, A2 no refinement, A3 carry-over vs reset, A4 per-agent H states, A5 kinematic inputs only.
- [ ] Cross-dataset test on Metrica (`role_mode="gk_only"`).

## Training defaults (proposal)
AdamW, lr 3e-4, batch 64, ≤ 60 epochs with early stopping, 3 seeds, d = 128, y-reflection augmentation on train.

## Changelog
- **2026-11-13** — Scaffold: `CLAUDE.md`, `plan.md`, `htf/data.py`, `requirements.txt`, `.gitignore`.
