# Is HRM used as a hierarchy? Analysis and action plan

Status (2026-12-08): **analysis run on `refine` and on HRM + history (retrained, seed 0); both show the same pattern. The fixes below are not started.**

## The question
HRM ties the LSTM and B3 on players and helps a little on the ball (findings.md). That only measures outputs. The real question is whether the high and low modules took on different roles on the pitch, or whether HRM behaves like any network of its size.

## How to measure it
`python3 -m analysis.hrm_analysis --run <HRM run> --control <B3 run>` (about 1.5 min on the M2). It writes `analysis/output/<run>/report.md`, `results.json` and `figures.png`. Five measurements, all on `val`, nothing retrained:

| measurement | the hierarchy works if... |
|---|---|
| **Knockouts:** switch one part off at test time (`analysis/hrm_trace.py`) | removing the high level, the low level's interaction, or refinement each costs accuracy |
| **Iteration dynamics:** how much each update changes z_L and z_H | later steps and segments still change the forecast, and improve it |
| **Low-level attention:** by relation and by distance | it concentrates on nearby agents (local interaction) |
| **Slowness:** change between windows 1 s apart, relative to random pairs | z_H changes less than z_L |
| **Probes:** ridge regressions to player- and team-level quantities, now and 4 s ahead | z_H carries team-level information better than pooled agent states, and better than B3's encoder |

Works with `htf` HRM runs (any options), NAS trials (`ResizedHRMCore`) and the candidate `refine`. The tracer reproduces each model's forecasts exactly (`tests/test_hrm_analysis.py`).

## First result: `refine` (HRM + history with forecast feedback, 25 epochs, seed 0)
Full report: [output/cand_refine_hrm_s0/report.md](output/cand_refine_hrm_s0/report.md). B3 control: `b3_s0_long` (19 epochs).

| check | result | verdict |
|---|---|---|
| High level, shuffled across windows | players +0.40 m, ball +2.11 m | **used** |
| Core message passing removed | players +0.27 m, ball +1.35 m | **used** |
| Edge features in the low-level attention removed | +0.004 / +0.04 m | **ignored** |
| Context removed / history removed | +0.01 / +0.18 m; +0.09 / +0.12 m | history used, context barely |
| Segments 2–4 removed | +0.000 / +0.013 m (forecast moves 2–5 cm per segment) | **refinement does no work** |
| Iterations | z_L changes 27% in the first step, under 1% per step by the last segment | converges to a fixed point |
| Low-level attention | self 5%, teammates 45%, opponents 49%, ball 2%; within 10 m, 0.9× the uniform share | **not local: close to uniform** |
| Slowness (lower = slower) | z_H 0.32, z_L 0.35, encoder 0.30, B3 encoder 0.29 | **z_H is not slow** |
| Team-level probes (8) | z_H no better than averaging the agent states, within ±0.02 R² | **not specialised** |
| Transition probe | z_H AUC 0.84, against 0.80 for the pooled encoders | slight edge |

**Reading:** HRM *uses* its high level, but as a global summary channel: a learned pooling of all agents that each agent reads back. It isn't a slow, team-level planner. It holds no more team information than averaging the agents, it changes as fast as the low level, and the refinement loop settles to a fixed point. The low level does pass messages, but almost uniformly, so it isn't the local interaction it's meant to be. In short, HRM is working as a set transformer with a global token, which is why it ties networks of similar size.

**Confirmed on HRM + history** (`runs/hrmhist_s0_full`, retrained here; 1.87 / 7.58 m, matching Inayah's 3 seeds). Report: [output/hrmhist_s0_full/report.md](output/hrmhist_s0_full/report.md).
- Even starker: **one cycle (4 low-level steps, 1 high-level update) matches the full 32-step, 4-segment loop** (−0.002 m players, −0.02 m ball).
- The high level is used mostly for the ball (shuffled: +0.13 / +1.02 m), changes *faster* than z_L between windows (0.51 vs 0.43), and is worse than pooled agents on team shape.
- Attention is mildly local (1.3× uniform within 10 m), and the edge features are still ignored.

Still to run with the full-schedule controls (`runs/b3_s0_full` and `runs/hrm_s0_full`, not trained yet), and on the NAS Stage B winner:
```
python3 -m analysis.hrm_analysis --run runs/hrmhist_s0_full --control runs/b3_s0_full   # Inayah's
python3 -m analysis.hrm_analysis --run runs/hrm_s0_full --control runs/b3_s0_full
python3 -m analysis.hrm_analysis --run nas/runs/B/c0003_hrm --control runs/b3_s0_full     # NAS Stage B winner
```

## Why: the design gives the hierarchy nothing to separate
1. **No time axis in the core.** The proposal's "fast reactions vs slow team plans" are two timescales of play. The core gets one static vector per agent (the encoder GRU's final state) and iterates on it, so "fast" and "slow" are iteration counts on a frozen snapshot, not seconds. All of the timing lives in the encoder (past) and the decoder (future, emitted in one shot).
2. **A static input makes a fixed point inevitable.** Repeating the same update on the same input converges. That's why refinement does nothing here, unlike on puzzles, where each step can change the answer's structure.
3. **The high level sees nothing new.** Its inputs are a pooling of z_L (which come from the same encoder) plus context, which it barely uses. Only the raw history gave it new information, and that is where the one consistent gain came from (ball 7.63 vs 7.90 m).
4. **Nothing rewards specialisation.** One ADE loss over all agents; nothing asks the high level for team-level quantities.
5. **The encoder already does the interaction.** Two attention layers per frame over all agents, plus a GRU. The core's low level repeats that, which may be why it doesn't need the edge features.
6. **Data.** Every core ties, and a bigger encoder overfits (`st`). Some of the gap may simply be 5 training matches.

## Action plan
Each fix gets the same check: rerun `analysis.hrm_analysis` on the new model and look for the verdicts above to flip, then compare accuracy with the controls at a fixed epoch count, 3 seeds. Every fix also has a version for the LSTM and B3, so any gain is credited fairly.

### 1. Temporal HRM: the core steps through time (main fix; 1–2 days code, then Colab)
**Implemented and run (2026-12-08):** `thrm` separated the timescales (z_H slower than z_L) but trailed B3 at short range, and its attention stayed uniform. Revised as `thrm2` (damped-velocity start, local attention prior), with controls `thrm2_flat` and `tlstm2`. See findings.md.
Make the two timescales real:
- **Encoder:** per-frame GAT only (no GRU), giving one embedding per agent per observed frame.
- **Low level:** one step per frame (0.2 s), reading that frame's embedding: the fast module.
- **High level:** updates every 5 frames (1 s) from pooled z_L, context and the history: the slow module.
- **Forecast:** the same loop continues through the 20 future steps. The low level emits each step's displacement; between steps, edges are rebuilt from the predicted positions (reuse `candidate_architectures/heads.py` `RolloutHead` logic). The high level keeps updating every second.

Every step gets new input, so there is no fixed point and the timescales mean something. Deep supervision becomes the per-step loss.

**Controls, the same pipeline with other cores:**
- **LSTM** stepping per frame: a real temporal LSTM, close to the proposal's B1, but with the graph.
- **Flat HRM:** the high level updated every step. This is ablation A1 in spirit: is the *separation* of timescales what helps?
- **B3:** the existing GAT + GRU.

**Success:** the hierarchy verdicts flip (z_H slower than z_L, specialised on team probes, steps that matter), and HRM beats flat HRM and the per-frame LSTM by more than the gate (0.04 m players or 0.2 m ball).

### 2. Give the slow state a slow job: carry-over (proposal ablation A3; hours, owner Jaejo)
Carry z_H across consecutive windows of a sequence (`carry_over_batches` exists in the loader), as HRM-Agent does. The high level then integrates over tens of seconds, a timescale nothing else in the model sees. Do it with Fix 1 if possible. **Success:** z_H slowness well below z_L, and gains in settled play (the proposal's H3).

### 3. Ask the high level for team-level outputs (hours; any HRM)
Add a small auxiliary head on z_H: each team's centroid displacement and spread change over the next 4 s, plus whether possession changes. Weight it about 0.1 against the ADE loss. It's cheap and directly tests whether specialisation helps the forecast. **Success:** the team probes improve *and* ADE does not get worse; check the knockout delta of z_H grows.

### 4. Make the low level local (hours; any HRM, and B3's encoder too)
The edge bias is ignored. Initialise a distance prior in the low-level attention (bias = −w · distance, w learned per head, starting at about 0.1 per metre), or restrict it to the k nearest agents. **Success:** attention within 10 m at 2× or more the uniform share, and no loss in accuracy. Do the same in `GraphEncoder` so B3 and the LSTM benefit equally.

### 5. Let the high level choose among ball futures (1 day; changes the reported metric)
The ball is where team-level reasoning should matter, and ADE forces a hedged average. Have z_H pick among K ball modes (pass left / pass right / carry), and report min-of-K ADE next to ADE. Agree with the team first: it changes what the paper reports.

**Not recommended:** more refinement segments, or feedback alone. `refine` already feeds back its own forecast, and refinement still does no work.

## Order
1. Rerun the analysis on Inayah's HRM + history and the NAS Stage B winner (30 min). If they show the same pattern, the diagnosis holds for the report.
2. Fixes 4 and 3 (cheap, independent). Each is a short Colab run plus the analysis.
3. Fix 1 with its controls; Fix 2 inside it if Jaejo's carry-over is ready.
4. Fix 5 only if the team agrees to report a multimodal metric.

**For the paper either way:** the analysis turns "HRM ties" into an explanation. As implemented, the hierarchy has no time axis to separate, so it collapses into a global summary channel, measured by knockouts, probes, slowness and attention locality.
