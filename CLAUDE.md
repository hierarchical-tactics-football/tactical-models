# CLAUDE.md — tactical-models

Model code for the CSC413 project *"Thinking Fast and Slow on the Pitch"*, which forecasts the next 4 s (20 steps at 5 Hz) for 22 players + ball from 4 s of tracking. **This repo's job is the shared graph encoder and the interchangeable cores behind it**: a baseline LSTM core and the HRM core, plus the shared decoder. **Current focus and milestones live in [plan.md](plan.md).** Read it first, and update it when you finish or change something. Don't start work plan.md lists as out of scope.

## Architecture contract
```
GraphEncoder(batch)  -> x̃ (B, 23, d)          per-frame GAT + GRU shared over agents, d = 128
Core(x̃, batch)       -> z (B, 23, d_out)      IdentityCore (B3) | LSTMCore | HRMCore
                        or [z_1, ..., z_M]     one per supervised segment (HRM); last = final
Decoder(z)           -> Δ (B, 20, 23, 2)      metres; forecast = last_pos + cumsum(Δ)
```
- `batch` is the loader's dict. Cores may read any field except the targets (`y_fut`, `mask_fut`), and never encoder internals. The encoder doesn't know which core follows it.
- A core returning a list gets deep supervision: `training_loss` (in `htf/models/__init__.py`) averages the loss over segments; `Forecaster.forward` returns the last segment's forecast for evaluation.
- Swapping cores must not require changing the encoder or decoder.
- **Deviation from the proposal:** the proposal's B1 LSTM sees no graph. Here the LSTM baseline is `GraphEncoder + LSTMCore`, so the LSTM-vs-HRM comparison isolates the core. State this in the report.

## Findings
Qualitative results and what we learned from each run go in [findings.md](findings.md), with dated sections. plan.md has status only. **Compare cores at a fixed epoch count (`--epochs E`), never at a fixed time budget**; findings.md explains why.

## Read before writing model code
1. `../data-pipeline/proposal/proposal.tex` — §4 "Model Architecture" (graph encoder, HRM core, decoder, baselines B1–B4, ablations A1–A5) is the spec.
2. `../data-pipeline/plan.md` §6 "Hand-off to the GNN" — what the encoder gets and the first target (B3).
3. `../data-pipeline/CLAUDE.md` — data interface cheat-sheet and invariants.
4. `../data-pipeline/exploratory-data-analysis/dfl_metrica/README.md` — full tensor table, slot layout, carry-over loop example.

## Three sibling repos (each its own GitHub repo)
```
hierarchical-tactics-football/        not a repo itself — never run git here
  data-pipeline/      data, loader (soccer_dataset.py), proposal     -> read-only from here
  tactical-models/    this repo: encoder, HRM core, baselines, training
  research-evaluation/  later: metrics, error analysis, figures
```
Clone all three side by side. Start sessions in this repo with read access to the data repo:
`claude --add-dir ../data-pipeline` (or `/add-dir ../data-pipeline`).

## Getting data
Never copy the loader or `.npz` files into this repo. Use [htf/data.py](htf/data.py):
```python
from htf.data import SoccerWindows, make_loader, carry_over_batches, edge_features
train = SoccerWindows(split="train", augment=True)        # train | val | test | metrica
val   = SoccerWindows(split="val")
loader = make_loader(train, batch_size=64, shuffle=True)
```
Data root defaults to `../data-pipeline/exploratory-data-analysis/dfl_metrica`; override with `HTF_DATA_ROOT`.
Key shapes (B, N = 23): `x_obs (B,20,N,9)` normalized; `mask_obs`, `mask_fut (B,20,N)`; `y_fut (B,20,N,2)` and `last_pos (B,N,2)` in metres; `agent_type`, `team`, `role (B,N)`; `context (B,3)`; `last_event (B,)`; `edge_features(pos, team, mask) -> (...,N,N,4)` in the units of `pos`.

## Invariants
- Slots 0–10 home, 11–21 away, 22 ball. Models must be permutation-equivariant over agents: no slot-index or player-identity embeddings.
- Mask missing agents in attention/messages and in the loss (`mask_fut`); don't rely on zeroed features.
- Predict displacements, cumsum, add to `last_pos`; losses and reported errors in **metres**.
- Report ADE/FDE at 1–4 s, players and ball separately, transition vs settled, mean ± std over 3 seeds.
- Selection on `val` only; touch `test` and `metrica` only for final numbers. Models evaluated on Metrica train with `role_mode="gk_only"`.
- Ethics: never report fatigue/load features per player; no rankings of named players.

## Git
Commit and push only within this repo. Don't edit `../data-pipeline` from a session here — if the data or loader needs a change, write it up (or ask) and make it in a data-pipeline session.

## Commands
```bash
pip install -r requirements.txt
python -c "from htf.data import SoccerWindows; print(len(SoccerWindows(split='train')))"   # 12427
python3 tests/test_models.py        # shapes, agent-order equivariance, masking (run after any model change)
python3 tests/test_nas.py           # architecture search: resized modules match originals, scheduler, resume
python3 tests/test_candidate_architectures.py   # every candidate model and core (about 4 min)
python3 -m candidate_architectures.train --list # candidate models; train one with --model NAME
python3 -m viz.run --run runs/<run> --pick transition   # animate a window with a model's forecast (viz/README.md)
python3 tests/test_viz.py
python3 -m analysis.hrm_analysis --run runs/<hrm run> --control runs/<b3 run>   # is the hierarchy used? (analysis/plan.md)
python3 scripts/check_b2.py         # metrics reproduce the constant-velocity reference
python3 scripts/overfit_batch.py    # --core b3: a model must overfit one batch
```
Build models with `htf.models.build_model("b3" | "lstm" | "hrm")`; register new cores in `CORES` in [htf/models/__init__.py](htf/models/__init__.py). On a Mac, MPS has bugs with `nn.GRUCell` and with reductions over 5-D tensors (see plan.md, "Implementation notes"); check new modules on both CPU and MPS.
