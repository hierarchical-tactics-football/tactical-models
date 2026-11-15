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
