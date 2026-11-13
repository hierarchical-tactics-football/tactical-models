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

**Status (2026-11-13):** metrics done and B2 reproduced (`python3 scripts/check_b2.py` → PASS). Next: `GraphEncoder`.

## Now: Week 2, graph encoder only (Rayyan)
1. [ ] Package layout: `htf/metrics.py` ✓, `htf/baselines.py` ✓ (B2), `scripts/` ✓, `htf/models/{encoder,cores,decoder}.py`, `htf/train.py`.
2. [x] `htf/metrics.py`: masked errors in metres, ADE@h and FDE@h for h = 1–4 s, split by player/ball and by transition/settled. Check: B2 constant velocity (velocity over the last 0.4 s) on all DFL matches gives player **FDE** ≈ 0.86 / 2.54 / 7.17 m at 1 / 2 / 4 s and ball FDE ≈ 28.9 m at 4 s (`../data-pipeline/plan.md` §2; those numbers are point errors at the horizon).
3. [ ] `GraphEncoder`: `x_obs[:, t]` plus `agent_type` and `role` embeddings; edges from `edge_features(obs_pos[:, t], team, mask_obs[:, t])`, scaled by (52.5, 34, 52.5); 2 GAT-style layers with messages `MLP([h_n, h_m, e_nm])` and masked attention; a GRU shared across agents over the 20 steps, giving `x̃ (B,23,128)`.
4. [ ] `Decoder` (MLP per agent → 20 displacements) and `IdentityCore`, which together give **B3**.
5. [ ] B3: overfit one batch, then train on `train` and early-stop on `val`. Report against B2.
6. [ ] Freeze the `Core` interface (a docstring and a shape test) so `LSTMCore` and `HRMCore` drop in without touching the encoder.

## Next: once B3 works
- `LSTMCore`: the LSTM baseline, plugged into the same encoder and decoder.
- `HRMCore` (Inayah): plugged into the same interface; segments and refinement live inside the core.

## Out of scope for now
These belong to later weeks or other repos. Don't start them here yet: carry-over training, B4 (compute-matched stack), ablations A1–A5, the Metrica cross-dataset test, and error analysis and figures (`../research-evaluation`).

## Training defaults (proposal §4)
AdamW, lr 3e-4, batch 64, ≤ 60 epochs with early stopping on `val`, d = 128, y-reflection augmentation on train (`augment=True`), 3 seeds for reported numbers.

## Changelog
- **2026-11-13**: `htf/metrics.py` (ErrorMeter, masked ADE loss), `htf/baselines.py` (B2), `scripts/check_b2.py`. B2 on all DFL: player FDE 0.86 / 2.54 / 7.17 m, ball FDE@4s 28.88 m, matching data-pipeline.
- **2026-11-13**: Re-scoped plan to this repo's job (shared encoder + swappable cores). Added the architecture contract to CLAUDE.md. Noted the LSTM-baseline deviation.
- **2026-11-13**: Scaffold: `CLAUDE.md`, `plan.md`, `htf/data.py`, `requirements.txt`, `.gitignore`.
