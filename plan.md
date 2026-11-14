# tactical-models: plan and status

## What this repo is for
One shared **graph encoder** (per-frame GNN + GRU over time) that feeds **interchangeable cores**, then a shared **decoder**:

```
batch ──► GraphEncoder ──► x̃ (B,23,128) ──► Core ──► z (B,23,d_out) ──► Decoder ──► Δ (B,20,23,2) ──► cumsum + last_pos (metres)
                                          ├─ IdentityCore  = B3 (graph-only baseline)
                                          ├─ LSTMCore      = LSTM baseline (GNN + LSTM)
                                          └─ HRMCore       = the proposed model (Inayah)
```

The interface contract is in [CLAUDE.md](CLAUDE.md#architecture-contract). For context, the full project (baselines B1–B4, ablations A1–A5, carry-over, the Metrica cross-test, the report) is in `../data-pipeline/proposal/proposal.tex` §4 and Table 3. Most of that is **not** this repo's job right now; see "Out of scope" below.

**Status (2026-11-13):** encoder, `IdentityCore` and decoder are implemented (B3, 340k parameters). Tests pass and B3 overfits one batch. Next: `htf/train.py` and the full B3 run.

## Now: Week 2, graph encoder only (Rayyan)
1. [ ] Package layout: `htf/metrics.py` ✓, `htf/baselines.py` ✓ (B2), `scripts/` ✓, `tests/` ✓, `htf/models/{encoder,cores,decoder}.py` ✓ (`build_model("b3")` in `htf/models/__init__.py`), `htf/train.py`.
2. [x] `htf/metrics.py`: masked errors in metres, ADE@h and FDE@h for h = 1–4 s, split by player/ball and by transition/settled. Check: B2 constant velocity (velocity over the last 0.4 s) on all DFL matches gives player **FDE** ≈ 0.86 / 2.54 / 7.17 m at 1 / 2 / 4 s and ball FDE ≈ 28.9 m at 4 s (`../data-pipeline/plan.md` §2; those numbers are point errors at the horizon).
3. [x] `GraphEncoder`: `x_obs[:, t]` plus `agent_type` and `role` embeddings; edges from `edge_features(obs_pos[:, t], team, mask_obs[:, t])`, scaled by (52.5, 34, 52.5); 2 GAT-style layers with messages `MLP([h_n, h_m, e_nm])` and masked attention; a GRU shared across agents over the 20 steps, giving `x̃ (B,23,128)`.
4. [x] `Decoder` (MLP per agent → 20 displacements) and `IdentityCore`, which together give **B3**.
5. [ ] B3: overfit one batch ✓ (`scripts/overfit_batch.py`: 4.77 → 0.68 m in 300 steps; constant velocity on that batch is 3.67 m). Still to do: `htf/train.py`, train on `train`, early-stop on `val`, report against B2.
6. [x] Freeze the `Core` interface (docstring in `htf/models/cores.py`, shape/equivariance/masking tests in `tests/test_models.py`) so `LSTMCore` and `HRMCore` drop in without touching the encoder.

## Next: once B3 works
- `LSTMCore`: the LSTM baseline, plugged into the same encoder and decoder.
- `HRMCore` (Inayah): plugged into the same interface; segments and refinement live inside the core.

## Out of scope for now
These belong to later weeks or other repos. Don't start them here yet: carry-over training, B4 (compute-matched stack), ablations A1–A5, the Metrica cross-dataset test, and error analysis and figures (`../research-evaluation`).

## Implementation notes
- Pairwise tensors in the attention layers have width `d_pair = 64`, not 3d. The message MLP's first layer is split into three summed linear maps and its output layer is applied after aggregation; both are exact rewrites. With (N, N, 128) tensors a batch of 64 ran out of memory on a Mac GPU.
- The GRU cell is written by hand (`htf/models/encoder.py`). `nn.GRUCell` returned NaN on MPS with torch 2.1.1; CPU was fine.
- Edges are built after flattening to one graph per (window, step), because MPS can't reduce over 5-D tensors.
- An agent untracked at a step keeps its GRU state; an agent never tracked gets x̃ = 0.
- Speed: about 0.26 s per step at batch 64 on MPS, so roughly 50 s per training epoch.

## Training defaults (proposal §4)
AdamW, lr 3e-4, batch 64, ≤ 60 epochs with early stopping on `val`, d = 128, y-reflection augmentation on train (`augment=True`), 3 seeds for reported numbers.

## Changelog
- **2026-11-13**: `GraphEncoder`, `IdentityCore`, `Decoder`, `Forecaster`/`build_model`; `tests/test_models.py`; `scripts/overfit_batch.py` (PASS on MPS).
- **2026-11-13**: `htf/metrics.py` (ErrorMeter, masked ADE loss), `htf/baselines.py` (B2), `scripts/check_b2.py`. B2 on all DFL: player FDE 0.86 / 2.54 / 7.17 m, ball FDE@4s 28.88 m, matching data-pipeline.
- **2026-11-13**: Re-scoped plan to this repo's job (shared encoder + swappable cores). Added the architecture contract to CLAUDE.md. Noted the LSTM-baseline deviation.
- **2026-11-13**: Scaffold: `CLAUDE.md`, `plan.md`, `htf/data.py`, `requirements.txt`, `.gitignore`.
