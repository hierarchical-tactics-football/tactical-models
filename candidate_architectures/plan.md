# Candidate architectures: plan and status

Status (2026-11-29): **all models implemented and verified; none trained yet.** Hand-picked changes to the encoder, head or refinement, one hypothesis each, to train on Rayyan's Mac (M2, 8 GB) while the architecture search (`nas/`, PR #5) runs elsewhere. The search resizes and toggles what exists; these models change what it can't. This folder imports only `htf/`, never `nas/`, and edits neither.

## Why these
Checks on 2,500 random train windows, and timings on this Mac (findings.md, 2026-11-29):

| observation | response |
|---|---|
| The ball is within 2 m of a player in 64% of future steps (median 1.24 m) | `pointer` |
| Constant velocity has ADE@4s 3.13 m (players) / 13.77 m (ball); with decaying velocity 2.90 m (τ = 4 s) / 10.10 m (τ = 1–1.5 s) | `kin` starts from damped velocity |
| Node features are absolute positions / 52.5, so a 0.2 m step is a 0.004 change | `kin` adds local features in metres |
| The encoder keeps only one final GRU state, and agents are decoded independently | `st`, `rollout` |
| HRM's state stops changing within segment 1 | `refine` gives later segments new input |

Train ≈ val doesn't separate underfitting from irreducible noise. `st` (a different encoder with more capacity) is a partial test of that.

## Models
| `--model` | change | cores | compare with |
|---|---|---|---|
| `b3`, `lstm`, `hrm`, `hrm_hist` | controls, identical to `htf.models.build_model` | fixed | the existing 3-seed runs |
| `kin` | node features + offset from own last position and per-step displacement (metres); forecast = damped constant velocity (learned τ per agent type) + decoder, zero-initialised output layer | **b3**, lstm, hrm | same core |
| `pointer` | ball = per-step soft choice among the players' forecasts (detached) and its own free forecast, plus an offset; players unchanged | **b3**, lstm, hrm | same core, ball |
| `st` | 2 blocks of attention over time (per agent) then over agents (per frame, edge bias), and an attention readout; replaces GAT + GRU | **b3**, lstm, hrm | same core |
| `rollout` | decodes 4 × 1 s; between chunks, messages pass at the predicted positions | **b3**, lstm, hrm | same core |
| `refine` | HRM + history; each segment reads the previous forecast and corrects it. Couples core and decoder, so it's a whole forecaster | hrm | `hrm_hist` |
| `combo` | `kin` + `st` + `rollout` + `pointer` | **b3**, lstm, hrm | best of the above |

- **Bold** = default core; `--core` changes it, so anything that helps B3 can be tried on all three.
- `st` uses 2 blocks, not the 3 first planned: 3 gave 1.3 M parameters (3.8× B3), which would confound attention with capacity. At 902k it's still 2.7× B3 and close to HRM (791k), so a gain over B3 alone doesn't prove attention is the reason.
- `refine`, `combo` and the core overrides are larger than their controls; report parameters with every number.

## Run
```
python3 -m candidate_architectures.train --list
python3 -m candidate_architectures.train --model kin                  # same command resumes
python3 -m candidate_architectures.train --model kin --max-minutes 30
python3 -m candidate_architectures.train --model kin --core hrm
python3 -m candidate_architectures.compare --epoch 20
```
The recipe matches `htf/train.py` (60 epochs, patience 8, best epoch by player ADE@4s, `val` only). Outputs go to `runs/cand_<model>_<core>_s<seed>/`. Training keeps the Mac awake.

Order (seed 0): `kin`, `pointer`, `st`, `refine`, `rollout`, then `combo`.

Measured on MPS at batch 64, short bursts (5 steps). Earlier long runs here were about 1.6× slower per epoch than bursts suggest, so treat the time as a lower bound:

| model | parameters | s/step | train min/epoch | MPS memory |
|---|---:|---:|---:|---:|
| b3 | 340k | 0.28 | 0.9 | 2.5 GB |
| lstm | 606k | 0.34 | 1.1 | 3.4 GB |
| hrm / hrm_hist | 791k / 860k | 0.43 / 0.45 | 1.4 / 1.5 | 3.5 GB |
| kin | 341k | 0.28 | 0.9 | 2.6 GB |
| pointer | 432k | 0.28 | 0.9 | 2.6 GB |
| st | 902k | 0.39 | 1.3 | 2.4 GB |
| refine | 877k | 0.47 | 1.5 | 3.4 GB |
| rollout | 529k | 0.30 | 1.0 | 2.7 GB |
| combo | 1183k | 0.42 | 1.4 | 2.4 GB |
| combo, hrm core | 1633k | 0.66 | 2.1 | 4.8 GB |

## Reading the results
- Compare at a matched epoch (`compare`), never by time. A run marked `*` has fewer epochs than the row's E.
- Gate: players ≥ 0.04 m or ball ≥ 0.2 m better than the control, with no regression on the other. Then run seeds 1–2, and the same change on the other two cores.
- Six variants on one `val` match invites a lucky winner, so a one-seed pass is a candidate, not a result. `test` and `metrica` stay untouched.
- References (3 seeds, full schedule): B3 1.85 ± 0.02 / 7.90 ± 0.03, LSTM 1.87 ± 0.02 / 7.91 ± 0.09, HRM 1.86 ± 0.01 / 7.81 ± 0.14, HRM + history 1.86 ± 0.01 / 7.63 ± 0.06 (player / ball ADE@4s, m).

| run | epochs | player ADE@4s | ball ADE@4s | verdict |
|---|---:|---:|---:|---|
| (none yet) | | | | |

## Not included
- A multi-mode ball head: it changes the reported metric.
- Routing players to B3 and the ball to HRM: HRM + history already matches both.
- Levels, per-agent high-level states, B4, carry-over: proposal work with other owners.

## Verified (2026-11-29)
Every architecture runs from the single script:
- `python3 tests/test_candidate_architectures.py`, all 20 model/core pairs: shapes, finite gradients, agent-order equivariance, missing-agent and missing-step masking, targets never read, controls identical to the originals, `kin` starts at damped velocity, each overfits a batch, exact resume on CPU, changed settings refused.
- CPU and MPS losses agree within 5e-7 for all 20.
- `python3 -m candidate_architectures.train --model M --core C --smoke` on MPS: 20 of 20 pass.
- `combo --core hrm` killed with `kill -9` mid-epoch and resumed; time cap; bad `--model`/`--core` rejected.
