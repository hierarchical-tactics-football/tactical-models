# Findings

Qualitative results and interpretations from training runs, kept for the report and for later design decisions. Numbers are on `val` (DFL match J03WN1) in metres unless stated. **Single-seed, unconverged runs are indicative only.** plan.md tracks status; this file records what we learned and why.

## Comparison rule
Compare cores at a **fixed number of epochs**, never at a fixed wall-clock budget. Slower cores fit fewer epochs into the same minutes, so a time cap biases against them (B3 got 19 epochs in 30 min, the LSTM 16). Every run writes per-epoch metrics to `runs/<core>_s<seed>/history.json`, so a new core trained for E epochs can be compared with the others' best-so-far at epoch E without rerunning them.

Epoch-to-epoch noise in player ADE@4s is about ±0.04 m within one run. Treat gaps below about 0.05 m between single-seed runs as ties.

## 2026-11-15: B3 and LSTM baselines (seed 0)

| | B2 (constant velocity) | B3 (identity core) | LSTM core |
|---|---:|---:|---:|
| epochs (30-min cap) | — | 19 (best 18) | 16 (best 16) |
| player ADE@4s | 2.97 | 1.90 | 1.93 |
| player FDE@1 / 2 / 4 s | 0.85 / 2.48 / 6.95 | 0.50 / 1.57 / 4.48 | 0.55 / 1.61 / 4.48 |
| player ADE@4s, transition / settled | 3.32 / 2.68 | 2.12 / 1.71 | 2.13 / 1.76 |
| ball ADE@4s | 13.46 | 8.14 | 8.08 |
| ball FDE@4s | 28.24 | 15.87 | 15.77 |
| best-so-far player ADE@4s at epoch 16 | — | 1.94 | 1.93 |
| parameters | 0 | 340k | 606k |

**1. The graph encoder works.** Both learned models beat constant velocity by about 35% on player FDE@4s and about 44% on ball FDE@4s, at every horizon and in both phases. Transitions are harder than settled play for every model, as the EDA predicted.

**2. Per-agent recurrent depth adds nothing.** The LSTM core ties B3. This is structural, not a tuning problem. `LSTMCore` receives one vector per agent (x̃), feeds the same vector at every step, and returns one vector per agent. That makes it a deeper per-agent function of x̃, which the MLP decoder can already approximate. It has no new information: no other agents, no context, no time axis. The curves show it: the LSTM leads early (2.31 against 2.52 m at epoch 1, as extra depth helps optimisation) and the two merge by epoch 13–16. Read it as the control "recurrent depth without interaction", not a strong LSTM baseline. The proposal's B1 (a graph-free LSTM on each agent's own history) is a different model that we don't train here.

**3. Under-trained, not overfitting.** Training loss and `val` error pooled the same way (22 players + ball) are almost equal every epoch: at the end of B3's run, 2.16 m against about 2.17 m. With only 5 training matches, overfitting was the expected risk; instead training time or capacity is the limit. Both runs stopped on the time cap with `val` still improving.

**4. What this means for HRM.** The tie doesn't count against HRM. HRM adds exactly what the LSTM core lacks: agent-to-agent attention after encoding, team-level states, and match context. **No model has used the context features yet**, since neither the encoder nor the two baselines read `context` or `last_event`. The open risk is that the encoder already passes messages between agents at every frame, so HRM's gain may be small. The B4 and A1 ablations exist to tell those effects apart.

**5. The ball is the hard part.** Ball FDE@4s is about 16 m even for the learned models, against about 4.5 m for players. A pass is a multimodal event, and an ADE loss predicts the mean of the possible futures.

**6. Epochs get slower during a run.** Epoch time grew from about 60–70 s to 90–130 s within both runs, with the same work per epoch. Likely thermal throttling or MPS memory behaviour; not investigated. HRM runs will be longer, so watch it.

**Note for HRM runs:** HRM's training loss is the mean over its 4 segments, and early segments are worse than the last, so its train loss reads higher than the other cores' at the same quality. Compare cores only on `val`, which uses the last segment for every core.

**If HRM also ties:** suspect the encoder's single-vector bottleneck (x̃ is only the final GRU state) and under-training (no LR schedule yet), before concluding that the hierarchy doesn't help.

## 2026-11-21: first HRM run (seed 0, 16 epochs)

`python3 htf/train.py --core hrm --seed 0 --epochs 16`, `runs/hrm_s0`. Best epoch 15. About 31 s per epoch on Inayah's Mac (MPS), much faster than the 97 s smoke-test estimate, and epochs did not slow down during the run.

| | B3 | LSTM core | HRM core |
|---|---:|---:|---:|
| best-so-far player ADE@4s at epoch 16 | 1.94 | 1.93 | **1.91** |
| player FDE@1 / 2 / 4 s | 0.50 / 1.57 / 4.48 | 0.55 / 1.61 / 4.48 | 0.52 / 1.59 / 4.47 |
| player ADE@4s, transition / settled | 2.12 / 1.71 | 2.13 / 1.76 | 2.10 / 1.74 |
| ball ADE@4s | 8.14 | 8.08 | **7.89** |
| ball FDE@4s | 15.87 | 15.77 | **15.38** |
| parameters | 340k | 606k | 791k |

(B3 and LSTM columns are their best runs from 2026-11-15; B3's is at 19 epochs, so the epoch-16 row is the fair comparison.)

**1. Players: a tie.** 1.91 against 1.93–1.94 m is inside the ±0.05 m single-seed noise. No transition-specific gain either (2.10 vs 2.12 m).
**2. Ball: a small, possibly real gain.** Ball ADE@4s 7.89 against 8.08–8.14 m (about 3%), and FDE@4s 15.38 against 15.77–15.87 m. Ball is the one agent paired with the context slot of z_H, the only place match context (`context`, `last_event`) enters any model, so this is where context would show first. Needs 3 seeds before claiming it.
**3. Still improving.** Val error was still falling at epoch 15–16 (train 2.12 m), so this is not HRM's final number; run the full schedule (≤ 60 epochs, patience 8) for all cores.

## 2026-11-21: full schedule, all three cores (seed 0)

Same Mac, same settings: `--epochs 60 --patience 8`, `runs/<core>_s0_full`. Every run stopped on early stopping, not the cap.

| | B3 | LSTM core | HRM core |
|---|---:|---:|---:|
| epochs run (best) | 49 (41) | 27 (19) | 42 (34) |
| s per epoch | 23 | 26 | 32 |
| player ADE@4s | **1.85** | 1.89 | 1.86 |
| player FDE@1 / 2 / 4 s | 0.48 / 1.53 / 4.36 | 0.50 / 1.56 / 4.45 | 0.49 / 1.53 / 4.38 |
| player ADE@4s, transition / settled | 2.07 / 1.66 | 2.12 / 1.69 | 2.08 / 1.67 |
| ball ADE@4s | 7.91 | 7.99 | **7.86** |
| ball FDE@4s | 15.55 | 15.63 | **15.34** |

**1. All three tie once trained to convergence.** Player ADE@4s spans 1.85–1.89 m, inside single-seed noise. HRM's ball edge from the 16-epoch run (0.25 m) shrank to 0.05 m against B3; ball FDE@4s is still 0.2 m lower, but that is one seed.
**2. The 16-epoch "ball gain" was mostly HRM converging faster on the ball, not a better end point.**
**3. No transition-specific gain** (2.08 vs 2.07 m), so H1's "gain during transitions" is not supported yet.
**4. Next suspects, per the 2026-11-15 note:** the encoder's single-vector bottleneck (x̃ is only the final GRU state, so the core never sees the time axis) and no LR schedule. The A2 test (more segments at test time) and the one-step gradient comparison are the planned refinement checks.

## 2026-11-21: refinement checks (one-step gradient, A2), seed 0

New options: `--one-step-grad`, `--segments M` (train.py), `n_segments_eval` + `scripts/eval_segments.py` (test-time segment sweep on `val`). Same schedule as above (60 epochs, patience 8).

| HRM variant | epochs (best) | s/epoch | player ADE@4s | player trans. | ball ADE@4s | ball FDE@4s |
|---|---:|---:|---:|---:|---:|---:|
| full backprop, M = 4 (`hrm_s0_full`) | 42 (34) | 32 | 1.86 | 2.08 | 7.86 | 15.34 |
| one-step gradient, M = 4 (`hrm_onestep_s0`) | 47 (39) | 27 | **1.85** | **2.05** | **7.81** | 15.33 |
| full backprop, M = 1 (`hrm_m1_s0`, A2) | 21 (13) | 25 | 1.90 | 2.15 | 7.84 | **15.26** |
| B3, for reference | 49 (41) | 23 | 1.85 | 2.07 | 7.91 | 15.55 |

Test-time segment sweep (player ADE@4s on `val`, M_test = 1 / 2 / 4 / 6 / 8 / 12):
- full backprop, trained M = 4: 1.86 / 1.86 / 1.86 / 1.86 / 1.86 / 1.86
- one-step, trained M = 4: 1.86 / 1.85 / 1.85 / 1.85 / 1.85 / 1.85
- trained M = 1: **1.90** / 2.29 / 2.35 / 2.35 / 2.35 / 2.35

**1. One-step gradient ties full backprop**, and is about 15% faster per epoch. Prefer it for the remaining runs unless 3 seeds say otherwise.
**2. Refinement segments do almost no work at test time.** A model trained with M = 4 gives the same answer after segment 1 as after segment 12: its state reaches a fixed point within the first segment. With the one-step gradient, segments 2–4 improve player ADE by only 0.01 m.
**3. Deep supervision makes extra segments safe, not useful.** Trained with M = 1, running more segments at test time hurts badly (1.90 → 2.35 m): the model never learned to take its own output as input. Trained with M = 4, extra segments are harmless.
**4. M = 1 vs M = 4 in training: 1.90 vs 1.86 m**, at the edge of single-seed noise. M = 1 peaked early (epoch 13) and stopped at 21, so the gap may be optimisation, not refinement. Needs 3 seeds.
**Reading for the report:** unlike ARC-AGI (where refinement gave most of HRM's gain), here the refinement loop contributes little or nothing, and HRM as a whole ties the graph-only B3. Consistent with x̃ being an information bottleneck: refining a state can't add information the core never received.

## 2026-11-22: three seeds (0, 1, 2), full schedule

Same settings as the 2026-11-21 full runs (`--epochs 60 --patience 8`, full backprop for HRM), `runs/<core>_s<seed>_full`. Every run stopped on early stopping. Mean ± std over 3 seeds, `val`, metres.

| | B3 | LSTM core | HRM core |
|---|---:|---:|---:|
| best epochs | 41 / 48 / 30 | 19 / 30 / 49 | 34 / 30 / 31 |
| player ADE@4s | **1.85 ± 0.02** | 1.87 ± 0.02 | 1.86 ± 0.01 |
| player FDE@4s | 4.37 ± 0.03 | 4.40 ± 0.05 | 4.38 ± 0.01 |
| player ADE@4s, transition | 2.07 ± 0.01 | 2.09 ± 0.03 | 2.07 ± 0.01 |
| player ADE@4s, settled | 1.66 ± 0.01 | 1.68 ± 0.02 | 1.67 ± 0.00 |
| ball ADE@4s | 7.90 ± 0.03 | 7.91 ± 0.09 | **7.81 ± 0.14** |
| ball FDE@4s | 15.52 ± 0.07 | 15.55 ± 0.13 | **15.27 ± 0.26** |

Per seed, player ADE@4s: B3 1.85 / 1.84 / 1.87, LSTM 1.89 / 1.86 / 1.85, HRM 1.86 / 1.85 / 1.86. Ball ADE@4s: B3 7.91 / 7.87 / 7.92, LSTM 7.99 / 7.91 / 7.82, HRM 7.86 / 7.65 / 7.92.

**1. Players: a confirmed tie.** All three means sit within 0.02 m, inside each other's seed spread, overall and in both phases. H1 ("HRM beats the LSTM at every horizon") is not supported on players.
**2. Ball: HRM is lowest on average but not reliably.** 7.81 against 7.90 m, but HRM's own spread (± 0.14) covers that gap, and seed 2 (7.92) is no better than B3. One seed (s1, 7.65) drives the mean. Report as "no significant difference"; at most a hint, consistent with the ball being the only agent tied to the context slot.
**3. HRM is the most consistent model** on players (std 0.006 vs 0.015–0.021 m), but its ball error varies most across seeds.
**4. Seed noise is about ±0.02 m on players and ±0.1–0.3 m on the ball.** Use these as the bar for any HRM change.

## 2026-11-22: HRM + history (3 seeds)

`--history` (not in the proposal): each high-level slot attends over its own 20-frame summary of the raw input (masked mean over the slot's agents of MLP(`x_obs[:, t]`) + frame embedding) before every f_H update. 859k parameters (HRM 791k). `runs/hrmhist_s<seed>_full`, same schedule. Mean ± std over 3 seeds, `val`, metres.

| | B3 | HRM | HRM + history |
|---|---:|---:|---:|
| best epochs | 41 / 48 / 30 | 34 / 30 / 31 | 18 / 35 / 38 |
| player ADE@4s | 1.85 ± 0.02 | 1.86 ± 0.01 | 1.86 ± 0.01 |
| player ADE@4s, transition / settled | 2.07 / 1.66 | 2.07 / 1.67 | 2.07 / 1.68 |
| ball ADE@4s | 7.90 ± 0.03 | 7.81 ± 0.14 | **7.63 ± 0.06** |
| ball FDE@4s | 15.52 ± 0.07 | 15.27 ± 0.26 | **14.99 ± 0.08** |

Per seed, ball ADE@4s: B3 7.91 / 7.87 / 7.92, HRM 7.86 / 7.65 / 7.92, HRM + history 7.69 / 7.63 / 7.58.

**1. Ball: the first consistent gain.** Every history seed beats every B3 seed. Ball ADE@4s is 3.4% lower than B3 (−0.27 m, about 10× B3's seed std) and FDE@4s 0.53 m lower. It is also more stable than plain HRM (std 0.06 vs 0.14).
**2. Players: unchanged.** 1.86 m, same as HRM and B3. The history only feeds the high-level slots, and players' own forecasts don't benefit.
**3. Why the ball:** the ball is the only agent whose high-level slot is its own history (slot 2 = ball + context). Seeing its own 4 s path in detail helps predict the next pass or carry, which the encoder's final GRU state apparently compresses away.
**4. Not yet attributable to the hierarchy.** HRM + history gets information no other model gets. The control is B3 (or the LSTM) with the same history read; if it gains as much, the gain is the information, not HRM. Until then, report it as "extra history helps the ball", not "HRM helps".

## 2026-11-22: B3 + history control (seed 0, 18 epochs, not converged)

`python3 htf/train.py --core b3 --history --seed 0 --max-minutes 28`, `runs/b3hist_s0`, on Rayyan's Mac (about 90 s per epoch; it stopped on the time cap after 18 epochs, with val still improving). `IdentityCore(history=True)` uses the same slot summaries as HRM's `--history` (masked mean over the slot's tracked agents of MLP(`x_obs[:, t]`) + frame embedding), and each agent attends over its own slot's 20 frames with a query from its x̃: z = x̃ + read. The ball is alone in its slot, so it reads its own path, the same information HRM's ball/context slot gets. 409k parameters (B3 340k). Compared at the same epoch with `runs/b3_s0_long` (same Mac, 19 epochs), selected by player ADE@4s within the first 18 epochs:

| | B3 (`b3_s0_long`) | B3 + history |
|---|---:|---:|
| best epoch (≤ 18) | 18 | 18 |
| player ADE@4s | 1.90 | 1.92 |
| player ADE@4s, transition | 2.12 | 2.14 |
| ball ADE@4s | 8.14 | 8.15 |
| ball FDE@4s | 15.87 | 15.89 |

**1. At 18 epochs the history read does nothing for B3.** Ball ADE@4s is 8.15 against 8.14 m and players are tied, far inside noise. For reference, plain HRM (no history) was already at 7.89 m on the ball by epoch 16 (2026-11-21).
**2. Provisional reading: the HRM + history ball gain is not just the extra information.** The same history read, attached to agents directly, doesn't help at this epoch count. It seems to need HRM's slot state (z_H plus context) to be useful. This is one seed on an unconverged run, so it doesn't settle anything yet.
**3. To settle it:** the full schedule (`--epochs 60 --patience 8`) for seeds 0–2, compared with B3's 7.90 ± 0.03 and HRM + history's 7.63 ± 0.06 m. Each run needs about 40–50 epochs, which is over an hour on this Mac or about 20 min on Inayah's.

## 2026-11-29: data checks behind the candidate architectures

Read-only checks on 2,500 random `train` windows (errors are ADE@4s in metres); no training. Models: `candidate_architectures/plan.md`.

**1. The ball stays near players.** In the forecast window, its median distance to the nearest player is 1.24 m; it is within 2 m in 64% of steps and within 4 m in 83%.
**2. Damped velocity is a much better physics reference than constant velocity.** Players 3.13 → 2.90 m (decay time 4 s), ball 13.77 → 10.10 m (1–1.5 s). B2 stays as the proposal defines it.
**3. Small leak in the velocity features.** Velocities are central differences at 25 Hz (data-pipeline README, note 9), so the last observed velocity uses the position 40 ms after the last observed step, inside the forecast window. On players it is closer to the next 0.2 s of motion than to the previous 0.2 s (RMS 0.59 vs 0.72 m/s). Every learned model reads it and B2 does not, so comparisons between learned models are fair, but their margin over B2 is slightly flattering, mostly at short horizons. The size of the effect on ADE is not measured. Fix for a data-pipeline session: use the backward difference at the last observed step; that would mean retraining everything, so the team should decide, or state it in the report.
**4. Correction to an earlier reading.** Train ≈ val shows there's no overfitting. It does not show that capacity isn't the limit: underfitting and irreducible noise look the same.

## 2026-12-01: candidate `kin` (seed 0, full schedule)

`python3 -m candidate_architectures.train --model kin`, `runs/cand_kin_b3_s0`, 341k parameters, MPS on Rayyan's Mac. B3 plus node features in metres (offset from own last position, per-step displacement) and a damped-velocity anchor. Early stopping at epoch 51, best epoch 43. Trained in two sessions (resumed after epoch 39). `val`, metres.

| | B3, same Mac, best within 19 epochs | `kin`, best within 19 epochs | B3 full schedule (seed 0; 3 seeds) | `kin` full schedule (seed 0) |
|---|---:|---:|---:|---:|
| best epoch | 18 | 19 | 41 | 43 |
| player ADE@4s | 1.902 | 1.860 | 1.85; 1.85 ± 0.02 | 1.825 |
| player ADE@4s, transition / settled | 2.12 / 1.71 | 2.07 / 1.68 | 2.07 / 1.66 | 2.05 / 1.63 |
| player FDE@1 / 2 / 4 s | 0.50 / 1.57 / 4.48 | 0.48 / 1.53 / 4.40 | 0.48 / 1.53 / 4.36 | 0.46 / 1.50 / 4.33 |
| ball ADE@4s | 8.14 | 7.93 | 7.91; 7.90 ± 0.03 | 7.80 |
| ball FDE@4s | 15.87 | 15.41 | 15.55; 15.52 ± 0.07 | 15.25 |

**1. It learns faster.** At 19 epochs it is ahead by 0.042 m on players and 0.21 m on the ball, just past the gate (0.04 / 0.2 m).
**2. At full schedule it misses the gate.** It is ahead by about 0.025 m on players and 0.11 m on the ball. The direction is the same on every row, but the player gap is about one seed std (0.02 m) and this is one seed. Report as "faster convergence; end-point gain not established". As with HRM at 16 epochs (2026-11-21), the early lead shrank.
**3. The full-schedule B3 ran on another Mac**, with different shuffling, so that column is a reference and not a matched control. The 19-epoch columns are the same Mac.
**4. Ball: not better than HRM + history** (7.63 ± 0.06 m over 3 seeds).
**5. First sign of overfitting.** Training loss against `val` pooled the same way (22 players + ball): 2.09 / 2.12 m at epoch 19, 1.99 / 2.09 m at epoch 43, 1.96 / 2.09 m at epoch 51. Training loss kept falling while `val` stayed flat. This is one model; B3's 19-epoch run doesn't reach that point.

## 2026-12-01: candidate `pointer` (seed 0, stopped early at epoch 29)

`python3 -m candidate_architectures.train --model pointer`, `runs/cand_pointer_b3_s0`, 432k parameters, MPS on Rayyan's Mac. B3 with the ball's forecast replaced by a per-step soft choice among the players' forecasts and its own free forecast. Players' forecasts are B3's, unchanged. Early stopping at epoch 29, best epoch 21. `val`, metres.

| | B3, same Mac | `kin` | `pointer` |
|---|---:|---:|---:|
| ball ADE@4s, best player epoch within 19 epochs | 8.14 | 7.93 | 7.92 |
| ball ADE@4s, mean of epochs 15–19 | 8.15 | 8.03 | 7.93 |
| player ADE@4s, best within 19 epochs | 1.902 | 1.860 | 1.903 |
| at its own best epoch: player / ball ADE@4s / ball FDE@4s | – | 1.825 / 7.80 / 15.25 (epoch 43) | 1.894 / 7.83 / 15.41 (epoch 21) |

**1. Ball: ahead early, like `kin`.** At 19 epochs it is 0.22 m ahead of B3 on the ball (past the 0.2 m gate), and steadier across epochs 15–19. At its best epoch, 7.83 m, it is ahead of full-schedule B3 (7.91 m) by less than the gate, and behind HRM + history (7.63 ± 0.06 m).
**2. Players: same as B3, as designed** (1.903 vs 1.902 m at 19 epochs).
**3. The stopping rule cut this run short.** Epochs are selected and stopped on *player* ADE, which `pointer` doesn't change. Its player error is B3's and plateaued, so the run stopped at epoch 29, while the ball was still improving (7.78 m at epoch 28, below the selected epoch's 7.83). The full-schedule B3 runs needed 30–48 epochs. So this is not `pointer`'s end point on the ball. Changing the rule only for this model after seeing the result would favour it. A fair fix applies the same rule to every model (for example, select on the pooled 23-agent error), and is a team decision.

## 2026-12-06: candidate `st` (seed 0, full schedule)

`python3 -m candidate_architectures.train --model st`, `runs/cand_st_b3_s0`, 902k parameters (B3 340k), MPS on Rayyan's Mac. GAT + GRU replaced by 2 blocks of attention over time and over agents. Early stopping at epoch 40, best epoch 32. `val`, metres; training loss vs `val` pooled the same way (22 players + ball).

| | B3, same Mac | `kin` | `st` |
|---|---:|---:|---:|
| player / ball ADE@4s, best within 19 epochs | 1.902 / 8.14 | 1.860 / 7.93 | 1.894 / 7.91 |
| player / ball ADE@4s at its best epoch | – | 1.825 / 7.80 (epoch 43) | 1.861 / 7.94 (epoch 32) |
| train / `val`, epoch 15 | 2.19 / 2.24 | 2.13 / 2.18 | 2.12 / 2.18 |
| train / `val`, last epoch | 2.16 / 2.20 (epoch 19) | 1.96 / 2.09 (epoch 51) | 1.89 / 2.25 (epoch 40) |

**1. No gain.** Players 1.861 m against full-schedule B3's 1.85 m; ball 7.94 against 7.91 m. Both are within seed noise.
**2. It overfits.** After epoch 15, training loss fell from 2.12 to 1.89 m while `val` stayed at 2.18–2.25 m. The gap is 0.36 m at the end, against 0.13 m for `kin`.
**3. What this answers.** The earlier question (2026-11-29) was whether the models are short of capacity or hitting irreducible noise. A model with 2.7× B3's parameters and direct access to every observed step fits the training matches better but not the validation match. So more capacity and the time-axis bottleneck aren't what limits these models on 5 training matches: the data is. One seed, one architecture, so this is evidence, not proof. It is consistent with every core tying, and with the gains so far coming from inductive bias (`kin`'s anchor) and from extra inputs (HRM + history), not from size.

## 2026-12-06: candidate `refine` (seed 0, stopped at the 60-minute cap: 25 epochs, not converged)

`python3 -m candidate_architectures.train --model refine`, `runs/cand_refine_hrm_s0`, 877k parameters, MPS on Rayyan's Mac, about 2.3 min per epoch. HRM + history whose segments read the previous segment's forecast and correct it. Not converged (last improvement at epoch 22); the same command resumes. `val`, metres.

| | B3, same Mac | `refine` | HRM, 16 epochs (Inayah's Mac) | HRM + history, full (3 seeds) |
|---|---:|---:|---:|---:|
| player / ball ADE@4s, best within 19 epochs | 1.902 / 8.14 | 1.919 / 7.78 | 1.91 / 7.89 (16 epochs) | – |
| player / ball ADE@4s, best within 25 epochs | – | 1.897 / 7.96 | – | 1.86 ± 0.01 / 7.63 ± 0.06 |

**1. Ball: ahead of B3 and plain HRM early, like every candidate.** It hasn't yet reached HRM + history (7.63 m); its lowest ball error so far is 7.77 m. There is no matched per-epoch HRM + history run on this Mac, so whether the refinement adds anything beyond the history is open.
**2. Players: no better than B3.**
**3. Overfitting is starting:** training loss 2.02 m against `val` 2.18 m (pooled) at epoch 25, and the gap is growing.

## 2026-12-06: candidate architectures so far

The four trained candidates share one pattern: each gets to B3's level in fewer epochs, and the early lead shrinks by the end. None clears the gate against fully trained B3, and none beats HRM + history on the ball. `st` (most capacity) overfits most. The likely limit is the 5 training matches, not the architecture. The one consistent direction is `kin` (physics anchor, better on every metric by a margin within noise); it needs seeds 1–2 before it can be claimed.

## 2026-12-08: is HRM used as a hierarchy? (analysis of `refine`, preliminary)

`python3 -m analysis.hrm_analysis --run runs/cand_refine_hrm_s0 --control runs/b3_s0_long`. Full report in `analysis/output/cand_refine_hrm_s0/report.md`; method and action plan in `analysis/plan.md`. One checkpoint (HRM + history with forecast feedback, 25 epochs); the main HRM runs still need the same analysis. `val`, metres.

**1. The high level is used, as a global summary, not as a team-level planner.** Giving each window another window's z_H costs +0.40 m (players) and +2.11 m (ball). But z_H carries no more team-level information than averaging the agent states (8 probes, within ±0.02 R²), except a slight edge on detecting transitions (AUC 0.84 vs 0.80). And it changes as much between windows 1 s apart as the low level does (0.32 vs 0.35 of a random pair's distance).
**2. The low level passes messages, but not locally.** Removing interaction in the core costs +0.27 / +1.35 m. Its attention is close to uniform by distance (agents within 10 m get 0.9× the uniform share), and removing the edge features changes nothing (+0.004 m).
**3. Refinement does no work.** Segments 2–4 move the forecast 2–5 cm and leave its error unchanged; the states converge (z_L under 1% change per step by the end).
**4. Reading:** HRM is working as a set transformer with a global token, which explains why it ties networks of its size. The likely cause is design, not tuning: the core iterates on one static snapshot, so "fast" and "slow" are iteration counts, not timescales of play. Action plan: `analysis/plan.md` (main fix: a core that steps through time, low level per frame, high level per second).

## 2026-12-08: HRM + history retrained (seed 0) and analysed: the hierarchy isn't used as one

`python3 htf/train.py --core hrm --history --seed 0 --epochs 60 --patience 8 --out runs/hrmhist_s0_full` (MPS, about 2.1 min per epoch): early stopping at epoch 30, best epoch 22. Player ADE@4s 1.87, ball 7.58, ball FDE@4s 14.96 m. That reproduces Inayah's 3-seed result (1.86 ± 0.01 / 7.63 ± 0.06 / 14.99 ± 0.08), so this checkpoint stands in for the main HRM model. Analysis: `analysis/output/hrmhist_s0_full/report.md` (B3 control: `b3_s0_long`, 19 epochs; it only affects the probe comparison).

| check | result |
|---|---|
| one cycle only (4 low-level steps, 1 high-level update, 1 segment of 4) | **no loss**: −0.002 m players, −0.02 m ball |
| segments 2–4 removed | +0.002 / +0.03 m; forecast moves 24, 8, 3 cm between segments |
| high level shuffled across windows | +0.13 m players, **+1.02 m ball** |
| core message passing removed | +0.36 / +1.81 m |
| edge features / context / history removed | +0.008 / +0.01 m; +0.01 / +0.15 m; +0.03 / +0.20 m |
| slowness (lower = slower) | z_H 0.51, z_L 0.43, encoder 0.31: **the "slow" state is the fastest-changing** |
| team-level probes | z_H no better than averaging agents, and worse on team spread (0.67–0.68 vs 0.76–0.84); transition AUC 0.83 vs 0.80 |
| low-level attention within 10 m | 1.3× the uniform share (mildly local) |

**1. The recurrence is idle.** One HRM cycle does everything the 32-step, 4-segment loop does. The extra depth that defines HRM contributes nothing here.
**2. The high level is a learned global summary, used mostly for the ball,** not a slow team-level module. Consistent with the history gain being on the ball.
**3. Same pattern as `refine` (2026-12-08, preliminary), now on the main configuration.** The diagnosis in `analysis/plan.md` holds: the core iterates on one static snapshot, so the hierarchy has no timescales to separate. Next: the temporal HRM (fix 1 there).

## 2026-12-08: temporal HRM `thrm` (seed 0, Colab T4, data v1) and its analysis

`train("thrm")` in `candidate_architectures/colab.ipynb`, `runs/colab/cand_thrm_hrm_s0`, 670k parameters, about 86 s per epoch on a T4. Early stopping at epoch 39, best epoch 31. Analysis: `analysis/output/cand_thrm_hrm_s0/report.md` (B3 control `b3_s0_long`). `val`, metres.

| | player ADE@1s / ADE@4s / FDE@4s | ball ADE@4s / FDE@4s |
|---|---:|---:|
| `thrm` | 0.35 / 2.01 / 4.56 | 8.25 / 15.65 |
| B3 (3 seeds) | – / 1.85 / 4.37 | 7.90 / 15.52 |
| HRM + history (seed 0, this Mac) | 0.25 / 1.87 / 4.41 | 7.58 / 14.96 |

**1. Less accurate, and not from overfitting.** Its training loss plateaued near 2.2 m (B3 about 2.05). It is behind B3 at every epoch, and furthest behind at short range (0.35 m at 1 s against 0.25 m). Its low-level state also lost motion detail: current player speed is decodable with R² 0.85 from it, against 0.92 from B3's encoder. It had to rebuild every agent's motion from its state at every step.
**2. The timescales separated, for the first time.** Between windows 1 s apart, z_H moves 0.40 of a random pair's distance and z_L 0.48 (HRM + history: 0.51 vs 0.43, the wrong way round). The model relies on z_H heavily: shuffled across windows, +1.60 m players, +3.95 m ball.
**3. Still not specialised or local.** On team-level probes z_H is no better than pooled agents (transition AUC 0.84 vs 0.80 is the only edge). Low-level attention is uniform by distance (0.9× within 10 m), and the edge features are ignored (+0.003 m without them).
**4. Next: v2.** `thrm2` / `thrm2_flat` / `tlstm2` start each step from damped velocity (as `kin`) and add a learned distance penalty to the low-level attention. `thrm_flat` was stopped after 4 epochs, since it shares v1's problems; it is not reported.

## 2026-12-08: temporal HRM v2 `thrm2` (seed 0, Colab T4, data v1) and its analysis

`train("thrm2")`, `runs/colab/cand_thrm2_hrm_s0`, about 89 s per epoch on a T4. Early stopping at epoch 29, best epoch 21. Analysis: `analysis/output/cand_thrm2_hrm_s0/report.md`. `val`, metres.

| | `thrm` | `thrm2` | B3 (3 seeds) | HRM + history |
|---|---:|---:|---:|---:|
| player ADE@1s / ADE@4s / FDE@4s | 0.35 / 2.01 / 4.56 | 0.29 / 1.95 / 4.48 | – / 1.85 / 4.37 | 0.25 / 1.87 / 4.41 |
| ball ADE@4s / FDE@4s | 8.25 / 15.65 | 7.96 / 15.39 | 7.90 / 15.52 | 7.58 / 14.96 |
| attention within 10 m (× uniform) | 0.9× | 1.8× | | 1.3× |
| geometry removed (edge bias + distance prior) | +0.003 / +0.01 | +0.07 / +0.17 | | +0.01 / +0.01 |
| slowness z_H vs z_L (lower = slower) | 0.40 vs 0.48 | 0.42 vs 0.47 | | 0.51 vs 0.43 |
| team probes where z_H beats pooled agents | 1 of 9 | 0 of 9 | | 1 of 9 |

**1. The fixes did what they targeted.** The damped-velocity start cut the 1 s error (0.35 → 0.29 m), and the distance prior made the low level local (1.8× the uniform share within 10 m) and made geometry matter. The high level stayed slower than the low level.
**2. Still behind B3 on players (1.95 vs 1.85 m), level on the ball (7.96 vs 7.90), behind HRM + history.**
**3. It now overfits.** Training loss 1.92 m against about 2.22 m on `val` at the end; `val` stopped improving after epoch 21. `thrm` underfit; v2 fixed learning, and the 5 training matches are now the limit. That makes data v2 (4× the training windows) the right next test. B3 gained nothing on players from v2, but B3 wasn't overfitting.
**4. Not specialised.** The high level carries no team-level information beyond averaging the agents (0 of 9 probes), though the model relies on it (shuffled: +0.71 / +1.68 m).

## 2026-12-08: `thrm2` on data v2, first 9 epochs (seed 0, Colab T4, still training)

`train("thrm2")` with `DATA_VERSION = 2`, `runs/colab_v2/cand_thrm2_hrm_s0` (snapshot after a 60-minute session; about 6.2 min per epoch). Analysis with `HTF_DATA_ROOT` = v2, no probe control: `analysis/output/cand_thrm2_hrm_s0_v2/report.md`. `val` (the same windows as v1; velocities now past-only), metres.

| | players ADE@4s | ball ADE@4s | ball FDE@4s |
|---|---:|---:|---:|
| `thrm2` v2, epoch 9 | 1.879 | 7.53 | 14.63 |
| B3 v2 (T4) at epoch 9 / at its best (epoch 37) | 1.94 / 1.858 | 8.07 / 7.73 | not logged (corrected 2026-12-08: 15.89 was the v1 B3 run) |
| `thrm2` v1 (final, epoch 21) | 1.95 | 7.96 | 15.39 |

**1. The lowest ball error of any model so far, and ahead of B3 on the same data at the same epoch** on players too. Still improving at about 0.02 m per epoch on players. One seed, unfinished: provisional.
**2. More data removed the overfitting.** Training loss 2.10 against `val` 2.13 (pooled), against a 0.3 m gap on v1. On v1, B3 gained nothing on players from v2 (it wasn't overfitting); `thrm2` was, and gains.
**3. Analysis:** local low-level attention (2.2× the uniform share within 10 m); geometry matters (+0.05 m without it); heavy use of the high level (shuffled: +0.53 / +1.60 m); and the first team-level probe where z_H beats pooled agents (the defending team's displacement over 4 s, +0.044 R²). But z_H is no slower than z_L at this point (0.48 vs 0.46), unlike `thrm2` on v1 (0.42 vs 0.47).
**4. Next:** finish `thrm2`, then `thrm2_flat` on v2 (does the separate timescale cause the gain?), compared with B3 v2 at a matched epoch.

## 2026-12-08: `thrm2` on data v2 after 18 epochs (seed 0, still training)

Second 60-minute session; best epoch 16 (2 epochs without improvement). Analysis updated in `analysis/output/cand_thrm2_hrm_s0_v2/report.md` (v2 data, no probe control). `val`, metres.

| | players ADE@1s / ADE@4s / FDE@4s | ball ADE@4s / FDE@4s |
|---|---:|---:|
| `thrm2` v2, epoch 16 | 0.25 / 1.835 / 4.28 | 7.48 / 14.41 |
| B3 v2, best (epoch 37) / at epoch 16 | – / 1.858 / – ; 1.97 at epoch 16 | 7.73 ; 7.99 at epoch 16 |
| HRM + history v1 (3 seeds) | – / 1.86 ± 0.01 / – | 7.63 ± 0.06 / 14.99 ± 0.08 |

**1. Best model so far on both.** Players 1.835 against B3 v2's best 1.858 (−0.023, about one seed std: a tie until 3 seeds), reached in 16 epochs against B3's 37. Ball 7.48 against 7.73 (−0.25 m, past the 0.2 m gate, one seed). Lowest ball reading: 7.28 m at epoch 14.
**2. Overfitting is coming back, slowly.** Training loss against `val` (pooled): 2.10 / 2.13 at epoch 9, 1.99 / 2.09 at epoch 18. Expect early stopping within about 10 epochs.
**3. Analysis:** low-level attention local (2.3× the uniform share within 10 m); high level used heavily (shuffled: +0.49 / +1.42 m); z_H now beats pooled agents on 2 of 9 team/ball probes (the defending team's displacement over 4 s, +0.055 R²; the ball's displacement over 4 s); but z_H is still no slower than z_L between windows (0.48 vs 0.45).
**4. What it doesn't show yet:** whether the *separate timescales* cause the gain. That needs `thrm2_flat` on v2, and seeds 1–2.

## 2026-12-10: `thrm2_flat` on data v2: the separate timescale isn't what helps (seed 0)

`train("thrm2_flat")` (teammate's Colab T4), `runs/colab_v2/cand_thrm2_flat_hrm_s0`, 29 epochs saved, best epoch 26. Analysis: `analysis/output/cand_thrm2_flat_hrm_s0_v2/report.md`. `val`, metres; one seed each. `thrm2` is the 18-epoch snapshot (not finished); `tlstm2` is from a teammate's live log (about 14 epochs, plateaued).

| | players ADE@4s | ball ADE@4s |
|---|---:|---:|
| `thrm2` (high level every 1 s), best within 18 epochs | 1.835 | 7.48 |
| `thrm2_flat` (high level every frame), best within 18 epochs | 1.858 | 7.25 |
| `thrm2_flat`, best (epoch 26): also ball FDE@4s 14.44 | 1.836 | 7.29 |
| `tlstm2` (LSTM core, same pipeline), about 14 epochs | 1.88 | 7.88 |
| B3 v2, best (epoch 37) | 1.858 | 7.73 |

**1. Separating the timescales doesn't help.** At a matched epoch, flat and hierarchical tie on players (1.858 vs 1.835, within noise), and flat is better on the ball (7.25 vs 7.48). At its best, flat reaches the same player error as `thrm2` (1.836).
**2. The HRM-style core does help the ball, against an LSTM on the same pipeline:** 7.25–7.48 against about 7.88 for `tlstm2` and 7.73 for B3 v2. *(Corrected below, same day: `tlstm2` finished at 7.55, so this gap is smaller.)* Both HRM variants share what the LSTM lacks: attention among agents at every step (local, 2.3–2.6× the uniform share within 10 m) and a global high-level state that every agent reads. Knockouts show both are used heavily.
**3. The flat model's high level isn't slower or more team-specific either** (slowness 0.51 vs 0.47; 0 of 9 probes). In both variants, the high level works as a shared global summary, not as a slow planner.
**4. Reading:** the gains come from the core stepping through time with agent interaction and a shared global state, plus the damped-velocity start and more data, not from HRM's fast/slow hierarchy. That matches the ARC-AGI re-analysis, which attributed HRM's gains to refinement rather than hierarchy.
**Still needed:** `hrm_hist` on v2 (does the old HRM gain as much from v2 alone?), `thrm2` and `tlstm2` to completion, 3 seeds for the headline pair, and one final run on `test`.

## 2026-12-10: `tlstm2` on data v2 (seed 0): the LSTM core nearly catches up

`train("tlstm2")` (Colab T4), `runs/colab_v2/cand_tlstm2_lstm_s0`, 22 epochs saved, best epoch 20; 482k parameters (HRM variants 670k). It kept improving after the epoch-14 reading used above (1.88 / 7.88). `val`, metres; one seed each.

| | best within 18 epochs | best overall | ball FDE@4s (best) |
|---|---:|---:|---:|
| `thrm2_flat` | 1.858 / 7.25 | 1.836 / 7.29 (ep 26) | 14.44 |
| `thrm2` (stopped at 18) | 1.835 / 7.48 | – | 14.41 |
| `tlstm2` | 1.855 / 7.62 | 1.839 / 7.55 (ep 20) | 14.70 |
| B3 v2 | 1.91 / 7.88 | 1.858 / 7.73 (ep 37) | – |

**1. Players: every temporal model ties** (1.836–1.839 at their best), and edges B3 v2 (1.858) by about one seed std.
**2. Ball: the temporal pipeline helps, and the HRM core helps a little more.** LSTM 7.55 vs B3 7.73 (−0.18); flat HRM 7.29 vs LSTM 7.55 (−0.26, at the gate); hierarchical HRM 7.48 (−0.07 vs LSTM at its best so far). These are all one-seed gaps of 0.1–0.4 m, with ball seed noise of about ±0.1–0.3 m.
**3. Revised reading:** most of the gain over B3 comes from the temporal design (the core steps through time; damped-velocity start; predicted frames re-encoded with their graph) and from data v2. The HRM modules add a small ball gain over an LSTM core, which needs 3 seeds to confirm. The fast/slow separation adds nothing (flat ≥ hierarchical).
**Open:** `hrm_hist` on v2 (how much does the static HRM gain from data alone?), and seeds 1–2.

## 2026-12-11: original HRM + history on data v2 (seed 0, 18 epochs, still improving)

`train("hrm_hist")` (Colab T4, about 3.3 min per epoch), `runs/colab_v2/cand_hrm_hist_hrm_s0`; stopped by the session limit at epoch 18 while still improving (best at epoch 18). Analysis: `analysis/output/cand_hrm_hist_hrm_s0_v2/report.md`. `val`, metres; one seed each, best within 18 epochs.

| model (data v2) | players ADE@4s | ball ADE@4s |
|---|---:|---:|
| `hrm_hist` (static HRM + history) | 1.841 | 7.42 |
| `thrm2` (temporal HRM) | 1.835 | 7.48 |
| `thrm2_flat` (temporal, flat) | 1.858 | 7.25 |
| `tlstm2` (temporal LSTM) | 1.855 | 7.62 |
| B3 | 1.91 | 7.88 |

**1. With more data, the original HRM catches up with the temporal one.** At a matched epoch it ties `thrm2` (1.841 / 7.42 vs 1.835 / 7.48) and trails `thrm2_flat` on the ball by 0.17 m (under the gate). From v1 to v2 its ball error fell from 7.63 (3 seeds) to 7.42. So much of the gain attributed to the temporal design on 2026-12-10 came from the data.
**2. Its hierarchy is still idle on v2:** one cycle matches the full loop (+0.001 / +0.02 m), segments 2+ don't help (+0.006 / +0.06), z_H is faster-changing than z_L (0.56 vs 0.45) and not specialised (0 of 9 probes). Attention is mildly local (1.5×).
**3. Revised reading:** the robust result is that **HRM-family cores** (static or temporal: agent attention plus a shared global state) **beat B3 and the LSTM on the ball** with v2 data (7.25–7.48 vs 7.62–7.73), and tie on players. **Neither the recurrent loop nor the fast/slow separation is what helps**, in any variant we built. One seed each; seeds 1–2 decide.

## 2026-12-12: `thrm2` and `hrm_hist` on data v2, longer runs (seed 0)

`runs/colab_v2/cand_thrm2_hrm_s0` (28 epochs, best 23; 5 epochs without improvement, so patience hadn't run out) and `runs/colab_v2/cand_hrm_hist_hrm_s0` (31 epochs, early stopping, best 23). These replace the 18-epoch snapshots above. Analyses re-run in `analysis/output/cand_thrm2_hrm_s0_v2/` and `cand_hrm_hist_hrm_s0_v2/`. `val`, metres, one seed each.

| model (data v2, seed 0) | epochs (best) | best within 22 epochs | best overall | ball FDE@4s (best) |
|---|---:|---:|---:|---:|
| `thrm2` | 28 (23) | 1.829 / 7.26 | **1.819 / 7.23** | 14.15 |
| `hrm_hist` | 31 (23) | 1.841 / 7.33 | 1.830 / 7.40 | 14.59 |
| `thrm2_flat` | 29 (26) | 1.840 / 7.35 | 1.836 / 7.29 | 14.44 |
| `tlstm2` | 22 (20) | 1.839 / 7.55 | 1.839 / 7.55 | 14.70 |
| B3 | – (37) | – | 1.858 / 7.73 | – |

**1. `thrm2` now has the lowest error on both, but players are still a tie.** The four temporal/HRM models span 0.020 m on players, which is seed noise.
**2. The ball ranking holds:** HRM-family cores 7.23–7.40, LSTM 7.55, B3 7.73. `thrm2` vs B3 (−0.50) passes the 0.2 m gate; `thrm2` vs `tlstm2` (−0.32, or −0.29 within 22 epochs) does too, but is about the size of the largest ball seed noise.
**3. `thrm2` vs `thrm2_flat` is still undecided** (−0.017 / −0.06 at their best). The earlier flat advantage on the ball at 18 epochs has gone. There is no evidence that separate timescales help.
**4. The hierarchy diagnosis is unchanged.** `hrm_hist`: segments 2+ add nothing (−0.001 / +0.03 m when removed). `thrm2`: z_H is relied on (shuffled: +0.56 / +1.59 m) but is no slower than z_L (0.48 vs 0.45) and beats pooled agents on only 1 of 9 probes.

## 2026-12-12: 10 s of history (data v3): `thrm2` gains nothing (seed 0)

`train("thrm2")` with `DATA_VERSION = 3`, `runs/colab_v3/cand_thrm2_hrm_s0` (zip named `cand_thrm3_hrm_s0`; it is the `thrm2` model), 23 epochs, best 20, so patience hadn't run out. Analysis: `analysis/output/cand_thrm2_hrm_s0_v3/`.

Its own `val` gives 1.808 / 7.27, which looks better than v2's 1.819 / 7.23 on players. **That comparison is invalid:** v3's `val` keeps 1,597 of v2's 2,022 windows, and they are easier. All models on the same 1,597 forecast windows (best checkpoints, metres):

| | players ADE@4s | ball ADE@4s |
|---|---:|---:|
| `thrm2`, 4 s history (v2) | **1.775** | **7.11** |
| `hrm_hist` (v2) | 1.788 | 7.26 |
| `thrm2_flat` (v2) | 1.795 | 7.13 |
| `tlstm2` (v2) | 1.795 | 7.44 |
| `thrm2`, 10 s history (v3) | 1.808 | 7.27 |

**1. 10 s of history is not better, and slightly worse:** +0.033 m players (95% bootstrap interval over blocks of windows: 0.018 to 0.049), +0.16 m ball (0.00 to 0.31). The intervals cover window sampling within one match, not seeds; the gaps are below our gates (0.04 / 0.2 m), so read this as "no gain", not "10 s hurts".
**2. Confounded:** v3 has 23% fewer training windows (38,281 vs 49,410) and this run has fewer epochs (23 vs 28). Training v2 on only the v3-matched windows would separate history length from data size.
**3. More history did not create a slow level.** z_H is still no slower than z_L (0.46 vs 0.45) and beats pooled agents on 2 of 9 probes by at most 0.029. The model leans on z_H more (shuffled: +0.96 / +2.03 m, against +0.56 / +1.59), so z_H carries more window-specific state, but that doesn't improve the forecast.
**4. Decision: keep v2 for the paper.** For future work, a longer window alone is not the lever. Next candidates: a target that needs slow information (phase or possession supervision on z_H, or a 6–8 s forecast), and keeping the short-history windows by padding with `mask_obs` so that longer history doesn't cost training data.

## 2026-12-14: `thrm2_flat` on data v2, seeds 1 and 2

`train("thrm2_flat")` (Inayah's Colab T4), `runs/colab_v2/cand_thrm2_flat_hrm_s1` and `_s2`, data v2. Best epoch by `val` players ADE@4s. `val`, metres. Analysis reports added 2026-12-14 (next section).

| seed | epochs saved | best epoch | players ADE@4s | ball ADE@4s | ball FDE@4s |
|---|---:|---:|---:|---:|---:|
| 0 | 29 | 26 | 1.836 | 7.29 | 14.44 |
| 1 | 39 | 31 | 1.821 | 7.22 | 14.31 |
| 2 | 40 | 32 | 1.819 | 7.19 | 14.22 |
| mean ± sd | | | 1.825 ± 0.009 | 7.23 ± 0.05 | 14.32 ± 0.11 |

**1. Seed spread is small:** 0.017 m on players and 0.10 m on ball, in line with the noise we assumed (~0.02 / ~0.1 m). The seed-0 result holds.
**2. Seeds 1–2 trained longer** (best at epochs 31–32 against 26) and reach slightly lower errors (29 epochs saved for seed 0).
**Still needed:** seeds 1–2 of `thrm2` for the headline pair.

## 2026-12-14: seeds 1–2 for `thrm2_flat`, seed 1 for `thrm2` (data v2)

`runs/colab_v2/cand_thrm2_flat_hrm_s{1,2}` (early stopping at epochs 39 / 40, best 31 / 32) and `cand_thrm2_hrm_s1` (early stopping at 27, best 19). Analyses: `analysis/output/cand_thrm2_flat_hrm_s{1,2}_v2/`, `cand_thrm2_hrm_s1_v2/`. `val`, metres; player / ball ADE@4s. Extends the `thrm2_flat` section above with `thrm2` seed 1, a matched-epoch comparison and the analyses.

| | seed 0 | seed 1 | seed 2 | mean ± std, best overall | mean ± std, best within 27 epochs |
|---|---|---|---|---|---|
| `thrm2` (high level every 1 s) | 1.819 / 7.23 | 1.827 / 7.33 | – | 1.823 ± 0.006 / 7.28 ± 0.07 | 1.823 ± 0.006 / 7.28 ± 0.07 |
| `thrm2_flat` (every frame) | 1.836 / 7.29 | 1.821 / 7.22 | 1.819 / 7.19 | 1.825 ± 0.009 / 7.23 ± 0.05 | 1.839 ± 0.006 / 7.30 ± 0.04 |
| `hrm_hist` | 1.830 / 7.40 | | | | |
| `tlstm2` | 1.839 / 7.55 | | | | |

Seed 0 of `thrm2` (5 epochs without improvement) and `thrm2_flat` (3) were cut by the session limit before early stopping; seeds 1–2 ran to early stopping.

**1. The fast/slow separation doesn't improve the end point.** Run to early stopping, the single-rate model ties the hierarchical one on players (1.825 vs 1.823) and is slightly better on the ball (7.23 vs 7.28), both within seed spread.
**2. It does make training faster.** Within the first 22–27 epochs, `thrm2` leads `thrm2_flat` by about 0.016 m on players in every seed pairing (1.819–1.829 against 1.836–1.850); the flat model needs about 31 epochs to catch up. Same pattern as the static candidates (findings 2026-12-06): an early lead that closes. Report it as a convergence-speed effect, not an accuracy gain.
**3. The ball gain over the LSTM now holds across 5 HRM runs:** every temporal HRM seed (7.19–7.33) is below `tlstm2` (7.55), by 0.22–0.36 m. **Caveat:** `tlstm2` is still one seed, and its run was cut by the session limit only 2 epochs after its best, so it may be under-trained. `tlstm2` seeds 1–2, run to early stopping, are now the comparison that matters most.
**4. Players: still a tie** (1.819–1.836 across HRM seeds, LSTM 1.839).
**5. The diagnosis replicates across seeds.** In all five temporal runs z_H is no slower than z_L (0.47–0.49 vs 0.45–0.46), beats pooled agents on at most 1 of 9 probes, and is heavily used (shuffled: +0.56 / +1.42 m for `thrm2` s1; +2.7–3.1 / +3.3–3.4 m for flat s1–2). Low-level attention stays local (1.9–2.4× uniform within 10 m), and match context costs +0.01–0.03 / +0.15–0.27 m when removed.

## 2026-12-15: all v2 seeds except B3 1–2: the LSTM wins on players once trained long enough

New: `thrm2` s2, `tlstm2` s1–2, `hrm_hist` s1–2 (`runs/colab_v2/`). Analysis of `thrm2` s2: `analysis/output/cand_thrm2_hrm_s2_v2/`. `val`, metres, player / ball ADE@4s at the best player epoch.

| model | seed 0 | seed 1 | seed 2 | mean ± std | best epochs |
|---|---|---|---|---|---|
| `thrm2` | 1.819 / 7.23 | 1.827 / 7.33 | 1.818 / 7.33 | 1.822 ± 0.005 / 7.30 ± 0.06 | 23, 19, 29 |
| `thrm2_flat` | 1.836 / 7.29 † | 1.821 / 7.22 | 1.819 / 7.19 | 1.825 ± 0.010 / 7.23 ± 0.05 | 26, 31, 32 |
| `hrm_hist` | 1.830 / 7.40 | 1.817 / 7.44 † | 1.835 / 7.52 † | 1.827 ± 0.009 / 7.45 ± 0.06 | 23, 27, 28 |
| `tlstm2` | 1.839 / 7.55 † | **1.789** / 7.62 | 1.807 / 7.75 ‡ | 1.812 ± 0.025 / 7.64 ± 0.10 | 20, 43, 53 |

† cut by the session limit before early stopping (`thrm2_flat` s0: 3 epochs without improvement; `hrm_hist` s1: 5; `hrm_hist` s2: 0, still improving; `tlstm2` s0: 2, at epoch 22). ‡ reached the 60-epoch cap (7 without improvement).

Paired bootstrap over the 80 `val` sequences, forecasts averaged over each model's 3 seeds (difference, 95% interval):

| | players | ball |
|---|---|---|
| `thrm2` − `tlstm2` | +0.010 (−0.002, +0.021) | **−0.34 (−0.54, −0.18)** |
| `thrm2` − `tlstm2` (LSTM seeds 1–2, which finished) | **+0.024 (+0.012, +0.034)** | **−0.38 (−0.62, −0.20)** |
| `thrm2_flat` − `tlstm2` | +0.014 (+0.001, +0.027) | **−0.40 (−0.62, −0.22)** |
| `hrm_hist` − `tlstm2` | +0.016 (+0.003, +0.030) | −0.18 (−0.47, +0.04) |
| `thrm2` − `thrm2_flat` | −0.004 (−0.014, +0.006) | +0.06 (−0.04, +0.16) |

**1. Changed: players are no longer a tie.** Trained to convergence, the LSTM is about 1% better on players. Its two finished seeds (1.789, 1.807) beat every HRM run (1.817–1.836). The gap is largest at short range: ADE@1s 0.230 against 0.248–0.250 for the HRMs, shrinking to about 0.01–0.02 m at 4 s.
**2. Strengthened: the ball gain is real.** All six temporal and single-rate HRM runs (7.19–7.33) beat all three LSTM runs (7.55–7.75), from about 1 s onwards (equal before that) and in both phases (transition −0.21, settled −0.46 m for `thrm2`). Even at its lowest ball epoch, the LSTM reaches only 7.46. The static `hrm_hist`'s ball gain is not significant (two of its seeds are unfinished).
**3. The LSTM converges much more slowly:** best epochs 43–53, against 19–32 for the temporal HRMs. At 20 epochs the HRMs lead on both; the LSTM overtakes them on players after about 35–40 epochs. The earlier "tie" came from an LSTM run cut at epoch 22.
**4. Unchanged: the hierarchy speeds up training but not the final result.** `thrm2` vs `thrm2_flat` is a tie at the end, and within 20–27 epochs `thrm2` leads on players in every seed pairing (by 0.015–0.020 m). The `thrm2` s2 analysis matches the others: z_H 0.48 vs z_L 0.44 (no slower), 0 of 9 probes, shuffled z_H +0.49 / +1.43 m.
**5. Reading:** a trade-off. A per-agent LSTM models each player's own motion best; agent attention plus a shared state in the HRM core models the ball, which depends on everyone. Match context (only the HRM gets it) still accounts for up to half of the ball gap. An LSTM with context would settle that.
**To finish:** resume `tlstm2` s0 (most important: it is far from converged), `hrm_hist` s1–2, `thrm2_flat` s0, then B3 seeds 1–2 and one final `test` run.
