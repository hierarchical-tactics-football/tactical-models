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

**Status (2026-11-15):** `HRMCore` implemented and smoke-tested, ready for its first run. Earlier: encoder, `IdentityCore` and decoder are implemented (B3, 340k parameters). Tests pass and B3 overfits one batch. B3 trained for a short run and beats B2 on `val` (see item 5). `LSTMCore` trained once (30-minute cap): ties B3 within noise. Longer B3 run finished (val player ADE@4s 1.90 m).

## Now: Week 2, graph encoder only (Rayyan)
1. [x] Package layout: `htf/metrics.py` ✓, `htf/baselines.py` ✓ (B2), `scripts/` ✓, `tests/` ✓, `htf/models/{encoder,cores,decoder}.py` ✓ (`build_model("b3")` in `htf/models/__init__.py`), `htf/train.py` ✓.
2. [x] `htf/metrics.py`: masked errors in metres, ADE@h and FDE@h for h = 1–4 s, split by player/ball and by transition/settled. Check: B2 constant velocity (velocity over the last 0.4 s) on all DFL matches gives player **FDE** ≈ 0.86 / 2.54 / 7.17 m at 1 / 2 / 4 s and ball FDE ≈ 28.9 m at 4 s (`../data-pipeline/plan.md` §2; those numbers are point errors at the horizon).
3. [x] `GraphEncoder`: `x_obs[:, t]` plus `agent_type` and `role` embeddings; edges from `edge_features(obs_pos[:, t], team, mask_obs[:, t])`, scaled by (52.5, 34, 52.5); 2 GAT-style layers with messages `MLP([h_n, h_m, e_nm])` and masked attention; a GRU shared across agents over the 20 steps, giving `x̃ (B,23,128)`.
4. [x] `Decoder` (MLP per agent → 20 displacements) and `IdentityCore`, which together give **B3**.
5. [x] B3 trained (`python3 htf/train.py --core b3 --seed 0 --max-minutes 9`, seed 0). It stopped on the time budget after 6 epochs (about 80 s each), not on early stopping; best epoch 5. On `val` (metres), all DFL-val windows:

   | | B2 | B3 |
   |---|---:|---:|
   | player ADE@4s | 2.97 | 2.04 |
   | player FDE@1 / 2 / 4 s | 0.85 / 2.48 / 6.95 | 0.59 / 1.69 / 4.73 |
   | ball ADE@4s | 13.46 | 8.93 |
   | ball FDE@4s | 28.24 | 17.13 |

   **Longer run** (`--max-minutes 30`, 19 epochs, `runs/b3_s0_long`, still stopped by the time cap): best epoch 18, val player ADE@4s **1.90 m**, player FDE@1 / 2 / 4 s 0.50 / 1.57 / 4.48 m, ball ADE@4s 8.14 m, ball FDE@4s 15.87 m. Improvement is slow and noisy now (val ADE@4s moved 2.01 → 1.94 → 1.90 over epochs 8–18, with ±0.04 wobble between epochs), and train loss is still falling (2.16 m), so B3 has not converged; early stopping with patience 8 would not have triggered yet. Expect the full schedule to need more than 19 epochs (about 30+ minutes per run).

   B3 beats B2 on every horizon and in both phases, so the encoder works. This is a short run: the val error was still falling (2.04 at epoch 5), so it is not B3's final number. The reported B3 needs the full schedule (≤ 60 epochs, patience 8) and 3 seeds, run together with the other cores. Results are in `runs/b3_s0/` (not committed).
6. [x] Freeze the `Core` interface (docstring in `htf/models/cores.py`, shape/equivariance/masking tests in `tests/test_models.py`) so `LSTMCore` and `HRMCore` drop in without touching the encoder.

## Next
- `LSTMCore` ✓ implemented (`htf/models/cores.py`, `--core lstm`): 2-layer LSTM per agent unrolled for 20 steps, input x̃ + a learned step embedding, final hidden state → shared decoder. 606k parameters in total (340k for B3). It sees only its own agent's x̃: no message passing in the core, no context. Passes the shape, equivariance and masking tests and overfits one batch on CPU (4.21 → 0.43 m in 200 steps, batch 16); forward and backward are finite on MPS. **Trained** (`python3 htf/train.py --core lstm --seed 0 --max-minutes 30`, 16 epochs at about 110 s each, stopped by the time cap, best epoch 16, `runs/lstm_s0`): val player ADE@4s **1.93 m**, FDE@1 / 2 / 4 s 0.55 / 1.61 / 4.48 m, ball ADE@4s 8.08 m, FDE@4s 15.77 m. Against B3 (1.90 m at 19 epochs, 1.96 m at epoch 16), this is a tie: the gap is smaller than the ±0.04 m epoch-to-epoch noise. Ball is also tied (8.08 vs 8.14 m). So a per-agent LSTM on top of the encoder adds nothing measurable over no core, with one seed and runs that hadn't converged. The LSTM core is also about 20% slower per epoch.
- `HRMCore` ✓ implemented (`htf/models/cores.py`, `--core hrm`), as proposal §4: `z_L (B,23,d)`, `z_H (B,3,d)` with slots by `agent_type` (in possession, out of possession, context/ball), N_c = 2 cycles × T = 4 steps, M = 4 deeply supervised segments (detached between segments, full backprop within), post-norm RMSNorm + SwiGLU blocks without biases. `f_L` attention gets a per-head bias from the last observed step's edge features; `c` embeds `context`, `last_event`, `last_event_by`; decoder input is `z_L + B(z_H)`. 451k core parameters, 791k in total. Tests pass; overfits one batch on CPU (4.28 → 0.33 m in 200 steps, batch 16); gradients finite on CPU and MPS; 1-epoch smoke test on MPS: about 97 s per epoch, val player ADE@4s 2.43 m (B3 2.52, LSTM 2.31 at epoch 1). Coordinate with Inayah, who owns the HRM core per the proposal.
- HRM **trained** (2026-11-21, seed 0, 16 epochs, about 31 s per epoch on Inayah's Mac, `runs/hrm_s0`): best-so-far val player ADE@4s **1.91 m** at epoch 16 (B3 1.94, LSTM 1.93: a tie); ball ADE@4s 7.89 m (B3 8.14, LSTM 8.08). Full schedule (60 epochs, patience 8, all three cores, seed 0, `runs/<core>_s0_full`): player ADE@4s B3 1.85, LSTM 1.89, HRM 1.86 m; ball ADE@4s 7.91 / 7.99 / 7.86 m. A tie. Refinement options added (2026-11-21): `--one-step-grad`, `--segments M`, `scripts/eval_segments.py`; one-step ties full backprop (1.85 m) and is faster; M = 1 gives 1.90 m; extra test-time segments do nothing. **3 seeds (2026-11-22):** player ADE@4s B3 1.85 ± 0.02, LSTM 1.87 ± 0.02, HRM 1.86 ± 0.01; ball 7.90 ± 0.03 / 7.91 ± 0.09 / 7.81 ± 0.14 m: a tie. **HRM + history (`--history`, 2026-11-22, 3 seeds):** ball ADE@4s 7.63 ± 0.06 m (B3 7.90), players unchanged (1.86); needs a B3 + history control before crediting HRM. **B3 + history control (`--core b3 --history`, 2026-11-22, seed 0, 18 epochs, time-capped):** ball ADE@4s 8.15 m against B3's 8.14 at the same epoch, players tied. So far the gain does not transfer to B3; full-schedule runs for 3 seeds are still needed. Details in findings.md. **Inayah now owns the HRM core, refinement, decoder and training.**

## Next variants (2026-11-22; run with `bash scripts/queue.sh`)
All off by default; existing runs and checkpoints are unchanged.
- `--core b3 --history`: B3 reads the same slot history as HRM's `--history` (control). Seed 0 at 18 epochs: no gain (findings.md).
- `--temporal-read` (encoder, any core): x̃ = final GRU state + an attention read over the agent's own per-step GRU states. Tests the single-vector bottleneck without changing the core interface.
- `--context` (encoder, any core): adds MLP(`context`, `last_event`, `last_event_by`) to x̃. Control for HRM being the only core with context.
- `--lr-schedule cosine`: 1 epoch of warmup, then cosine over `--epochs` (60). Early stopping can still end a run before the LR reaches 0.
- `--cycles`, `--t-steps` (HRM): size probe. Low priority: HRM has 2.3× B3's parameters and ties, and its state reaches a fixed point within one segment, so capacity isn't the limit. Test size again after the temporal read. Changing the number of levels or the high-level shape is ablations A1 and A4 (out of scope here); a resized HRM needs B4 resized too.

Queue order: B3 + history, seeds 0–2 → temporal read (b3, lstm, hrm) → context (b3, lstm) → cosine (b3, hrm) → HRM N_c = 3 and N_c = 1, all seed 0 and full schedule. About 5 h on Inayah's Mac. A variant that beats its `*_full` reference by more than the gate (players 0.04 m, ball 0.2 m) gets seeds 1–2.

## Neural architecture search (planned, branch `rayyan/nas`)
Aging evolution with successive-halving rungs over the shared encoder/decoder/training settings (Stage A, all cores) and HRM's high/low module sizes (Stage B, plus an equal-budget LSTM search). Resumable, so it runs on Inayah's Mac or Colab. Code written and smoke-tested (2026-11-24: Stage A/B/lstm, kill and resume, settings guard, time-budget pause), no real search run yet; the runbook is nas/plan.md §0: see [nas/plan.md](nas/plan.md). It uses its own resized copies of the HRM/LSTM cores and decoder (`nas/`), so nothing under `htf/` changed. Starts after the PR #4 queue, whose runs set the rung lengths.

## Candidate architectures (branch `rayyan/candidate-architectures`)
Six hand-picked models (`kin`, `pointer`, `st`, `refine`, `rollout`, `combo`), most usable with any core, trained locally while the search runs elsewhere: [candidate_architectures/plan.md](candidate_architectures/plan.md). Implemented and verified (2026-11-29). `kin` (seed 0, full schedule): player 1.825, ball 7.80 m, below the gate against B3 (1.85 / 7.91); `pointer` (seed 0): ball 7.83 m at its best player epoch, stopped at epoch 29 by the player-based stopping rule, so not its end point. `st` (seed 0): 1.861 / 7.94 m, no gain, overfits. `refine` (seed 0, 25 epochs, not converged): 1.897 / 7.96 m. One script: `python3 -m candidate_architectures.train --model NAME`.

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
- **2026-12-14**: `thrm2_flat` v2 seeds 1–2: 1.821 / 7.22 and 1.819 / 7.19 m; 3-seed mean 1.825 ± 0.009 / 7.23 ± 0.05 m.
- **2026-12-11**: `hrm_hist` v2 (18 epochs, still improving): 1.841 / 7.42 m, ties temporal HRM; HRM-family cores beat B3/LSTM on the ball; hierarchy idle in all variants. Seeds next.
- **2026-12-10**: `tlstm2` v2: 1.839 / 7.55 m; the temporal design carries most of the gain over B3; HRM modules add a small ball gain over LSTM (needs seeds).
- **2026-12-10**: `thrm2_flat` v2: 1.836 / 7.29 m, ties `thrm2` on players and is better on the ball: the separate timescale doesn't help; the interacting temporal core does (vs `tlstm2` about 1.88 / 7.88).
- **2026-12-08**: `thrm2` v2, 18 epochs: players 1.835, ball 7.48 m (best so far; B3 v2 1.858 / 7.73). Next: `thrm2_flat`, `hrm_hist`, `tlstm2` on v2.
- **2026-12-08**: `thrm2` on data v2, 9 epochs (training): players 1.879, ball 7.53 m, ahead of B3 v2 at the same epoch; no overfitting (findings.md).
- **2026-12-08**: `thrm2` (v1, seed 0): 1.95 / 7.96 m; local attention and slow high level, but overfits. Next: `thrm2` / `thrm2_flat` on data v2.
- **2026-12-08**: `thrm` trained on Colab (2.01 / 8.25 m) and analysed: timescales separate, accuracy trails at short range. v2 models `thrm2`, `thrm2_flat`, `tlstm2` (damped-velocity start, local attention); notebook updated.
- **2026-12-08**: temporal HRM (`thrm`) and its controls (`thrm_flat`, `tlstm`) in `candidate_architectures/temporal.py`; the HRM analysis supports them. Not trained yet.
- **2026-12-08**: HRM + history retrained (seed 0, 1.87 / 7.58 m) and analysed: one HRM cycle matches the full loop; the high level is a global summary, not slow or team-specific (findings.md).
- **2026-12-08**: `analysis/`: HRM analysis (knockouts, iteration dynamics, attention locality, slowness, probes) and action plan; first run on `refine` in findings.md. `tests/test_hrm_analysis.py`.
- **2026-12-08**: `viz/`: forecast visualizer (animated game-state graph with true and predicted futures; `python3 -m viz.run`), `tests/test_viz.py`.
- **2026-12-06:** Data version 2 support: `htf/data.py` loads a data-only folder (`HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2`, data-pipeline PR #1); `htf/train.py --train-matches` and `scripts/learning_curve.sh` (dataset-expansion Step 0, not run yet). See `../data-pipeline/dataset-expansion/handoff.md`.
- **2026-12-06**: `st` and `refine` (partial) seed 0 trained; summary of the candidates in findings.md.
- **2026-12-01**: `kin` and `pointer` seed 0 trained; findings.md.
- **2026-12-01**: candidate architectures can train on a Colab GPU from VS Code (`make_bundle`, `check_device`, `colab.ipynb`); `train.py` keeps a fallback checkpoint. Not run on a T4 yet. `nas/colab.ipynb` clones the repos, which are private, so it needs a GitHub token as written.
- **2026-11-29**: `candidate_architectures/`: six new architectures, one training script, comparison tool, tests. Velocity-feature leak written up in findings.md (for data-pipeline).
- **2026-11-23**: `nas/`: architecture search code (ResizedHRMCore, search space, resumable trial training, ledger, aging evolution with rungs, analysis, Colab notebook) and `tests/test_nas.py`. Not run yet.
- **2026-11-23**: `nas/plan.md`: architecture search plan (no code yet).
- **2026-11-22**: encoder options `temporal_read`, `context` (`--temporal-read`, `--context`); `--lr-schedule cosine`; HRM `--cycles`/`--t-steps`; `model_kwargs` shared by train.py and eval_segments.py; `scripts/queue.sh` with the next 12 runs.
- **2026-11-22**: `IdentityCore(history=True)` / `SlotHistory` (`--core b3 --history`), the control for HRM's history read; added to the tests. Seed 0, 18 epochs: no gain over B3 (ball 8.15 vs 8.14 m).
- **2026-11-15**: Analysis of B3 vs LSTM moved to the new `findings.md` (why per-agent depth can't help, under-training, fixed-epoch comparison rule). Contract: cores may read any non-target batch field and may return one z per segment; `Forecaster.forward_all` and `training_loss` added, used by `htf/train.py` and `scripts/overfit_batch.py`. `HRMCore` added and registered as `hrm`.
- **2026-11-15**: LSTM seed 0, 16 epochs (30-minute cap): val player ADE@4s 1.93 m, ball 8.08 m; ties B3 (1.90 / 8.14 m) within noise.
- **2026-11-14**: `LSTMCore` added and registered as `lstm`; tests now run over every registered core. Longer B3 run (`runs/b3_s0_long`, 19 epochs / 30 minutes): val player ADE@4s 1.90 m, ball 8.14 m.
- **2026-11-14**: `htf/train.py`. B3 seed 0, 6 epochs (9-minute cap): val player ADE@4s 2.04 m vs B2 2.97 m; ball 8.93 vs 13.46 m.
- **2026-11-13**: `GraphEncoder`, `IdentityCore`, `Decoder`, `Forecaster`/`build_model`; `tests/test_models.py`; `scripts/overfit_batch.py` (PASS on MPS).
- **2026-11-13**: `htf/metrics.py` (ErrorMeter, masked ADE loss), `htf/baselines.py` (B2), `scripts/check_b2.py`. B2 on all DFL: player FDE 0.86 / 2.54 / 7.17 m, ball FDE@4s 28.88 m, matching data-pipeline.
- **2026-11-13**: Re-scoped plan to this repo's job (shared encoder + swappable cores). Added the architecture contract to CLAUDE.md. Noted the LSTM-baseline deviation.
- **2026-11-13**: Scaffold: `CLAUDE.md`, `plan.md`, `htf/data.py`, `requirements.txt`, `.gitignore`.
