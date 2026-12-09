# Candidate architectures: plan and status

Status (2026-11-29): **all models implemented and verified; `kin` trained (seed 0), `pointer` trained (seed 0) (2026-12-01).** Hand-picked changes to the encoder, head or refinement, one hypothesis each, to train on Rayyan's Mac (M2, 8 GB) while the architecture search (`nas/`, PR #5) runs elsewhere. The search resizes and toggles what exists; these models change what it can't. This folder imports only `htf/`, never `nas/`, and edits neither.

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

## Training on a Colab T4 from VS Code
**Status (2026-12-01): everything below is tested except on the T4 itself.** CUDA counts as verified once notebook cell 3 passes there. Until then, the speed is unknown.

1. `python3 -m candidate_architectures.make_bundle` writes `runs/colab_bundle.tar.gz` (25 MB): committed code plus the train and val matches (data v1 unless `HTF_DATA_ROOT` points elsewhere). Both repos are private, so this replaces cloning with a token. `test` and `metrica` aren't in it.
2. Open `candidate_architectures/colab.ipynb` → Select Kernel → Colab → New Colab Server → GPU → T4.
3. In the VS Code explorer, right-click the bundle → *Upload to Colab* (it lands in `/content`).
4. Run cells 1 (settings) and 2 (Drive + unpack); cell 3 (GPU check, about 10 min) is optional.
5. Run **one model cell at a time** (section 4: `thrm`, `thrm_flat`, `tlstm`, `hrm_hist`, `b3`). Runs go to `My Drive/htf-candidates-v1/runs/cand_<model>_<core>_s0/`, saved every epoch.
6. Section 5 compares the runs and writes `results.zip`; download it and `unzip results.zip -d runs/colab`.

- After a disconnect: reconnect and run all the cells again. Runs live on Drive, so at most one epoch is lost. `drive.mount` gives that server access to the whole Drive; `USE_DRIVE = False` avoids it, but then a lost server loses its runs.
- Free sessions last at most 12 h, end when idle, and GPU access isn't guaranteed. Google doesn't say what happens when VS Code closes, so assume the run stops. Use notebook cells only: the free tier forbids SSH and remote control.
- CUDA and MPS differ slightly, so compare a candidate with a `b3` run **from the same device** (`b3` is first in the queue). A run can't be resumed on another type of device.
- After changing code: commit, rebuild the bundle, and upload it again.

Tested locally: the bundle unpacked in an empty folder (all 20 pairs pass `check_device` on MPS; on Python 3.12 / torch 2.15, all 20 pass on CPU); every notebook cell run over two simulated sessions on smoke settings with Drive mounting faked, resuming in the second from Drive alone; a truncated `last.pt` falls back to `prev.pt`; a device change is refused.

## Reading the results
- Compare at a matched epoch (`compare`), never by time. A run marked `*` has fewer epochs than the row's E.
- Gate: players ≥ 0.04 m or ball ≥ 0.2 m better than the control, with no regression on the other. Then run seeds 1–2, and the same change on the other two cores.
- Six variants on one `val` match invites a lucky winner, so a one-seed pass is a candidate, not a result. `test` and `metrica` stay untouched.
- References (3 seeds, full schedule): B3 1.85 ± 0.02 / 7.90 ± 0.03, LSTM 1.87 ± 0.02 / 7.91 ± 0.09, HRM 1.86 ± 0.01 / 7.81 ± 0.14, HRM + history 1.86 ± 0.01 / 7.63 ± 0.06 (player / ball ADE@4s, m).

| run | epochs | player ADE@4s | ball ADE@4s | verdict |
|---|---:|---:|---:|---|
| `cand_kin_b3_s0` (MPS) | 51 (best 43) | 1.825 | 7.80 | misses the gate against full-schedule B3 (−0.025 / −0.11); clears it narrowly at 19 epochs (−0.042 / −0.21). Faster convergence; end point not established |
| `cand_pointer_b3_s0` (MPS) | 29 (best 21) | 1.894 | 7.83 | ball −0.22 at 19 epochs (passes); stopped early because selection uses player ADE, which `pointer` doesn't change, so its ball end point is unknown |
| `cand_st_b3_s0` (MPS) | 40 (best 32) | 1.861 | 7.94 | no gain; overfits (train 1.89 vs val 2.25 m pooled at the end): capacity isn't the limit |
| `cand_refine_hrm_s0` (MPS) | 25 (cap; best 22) | 1.897 | 7.96 | not converged; ball ahead of plain HRM early, not yet below HRM + history (7.63) |

## Temporal HRM (fix 1 from analysis/plan.md, 2026-12-08)
The HRM analysis found the hierarchy unused: one HRM cycle matches the whole loop, and the "slow" state changes faster than the fast one, because `HRMCore` iterates on one static summary. These three models step through time instead (`temporal.py`):

| `--model` | what | parameters | M2 s/step (batch 64) |
|---|---|---:|---:|
| `thrm` | per-frame graph encoder (no GRU); HRM low level every frame (0.2 s), high level every 5 frames (1 s), continuing through the 20 forecast steps with edges rebuilt from predicted positions | 670k | 0.76 |
| `thrm_flat` | the same, high level every frame: tests whether the *separation* of timescales helps | 670k | 0.82 |
| `tlstm` | the same pipeline, per-agent LSTM instead of the HRM modules (interaction only in the per-frame encoder) | 482k | 0.70 |

**Version 2** (after `thrm`'s first run; findings.md 2026-12-08): `thrm2`, `thrm2_flat`, `tlstm2` start every forecast step from damped velocity and learn a correction (as `kin`), and the HRM ones add a learned distance penalty to the low-level attention. Same sizes. `thrm` reached 2.01 / 8.25 m, behind B3, mostly at short range, but its high level became slower than its low level, as intended. **Run the v2 models; the notebook's model cells now use them.**

Compare with `b3` (340k), `hrm` and `hrm_hist` (791k / 860k) from `htf/train.py`. These are about 2.5× slower per step than HRM on the M2 (two encoder passes per window, 40 sequential steps), so train them on a Colab T4 (`colab.ipynb`: `MODELS = ["thrm", "thrm_flat", "tlstm"]`).

**Success** (gate as above, 3 seeds): `thrm` beats `thrm_flat` and `tlstm` by more than 0.04 m (players) or 0.2 m (ball), and `python3 -m analysis.hrm_analysis --run runs/cand_thrm_hrm_s0` flips the verdicts: z_H slower than z_L between windows, more team information than pooled agents, and the high level costing accuracy when shuffled.

### Retry on data v2 (after the v1 runs)
Is the limit the amount of data? The evidence is mixed:
- **For data being the limit (all on v1, 5 training matches):** every core ties on players, and the biggest model (`st`) overfits.
- **Against it, on players:** B3 trained on v2 (5 DFL + 18 SkillCorner matches, about 4× the windows) still gets 1.858 m on players. The ball improved slightly (7.73 vs 7.90 m, 1 seed, together with the velocity fix).

So more data of the v2 kind didn't move a *small* model's player error. But B3 may simply have nothing to gain from it, whereas `thrm`, with more parameters and a forecast that unrolls step by step, could. That makes v2 worth a retry for the temporal models.

How (Colab, same notebook):
1. On the Mac: `HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2 python3 -m candidate_architectures.make_bundle --out runs/v2/colab_bundle.tar.gz` (73 MB; already built for commit 0ea62b6).
2. On a new Colab server, upload `runs/v2/colab_bundle.tar.gz`, set `DATA_VERSION = 2` in cell 1, and run cells 1–2. Runs go to `My Drive/htf-candidates-v2/runs/`, next to the earlier v2 B3 run.
3. Run the `thrm2`, `thrm2_flat` and `tlstm2` cells. Skip `b3`: `cand_b3_b3_s0` already exists there (T4, 45 epochs), and its cell returns at once. Run `hrm_hist` if time allows. Epochs are about 4× longer than on v1 (about 2–2.5 h per temporal model on a T4).

Read it as: each model's v2 result against its own v1 result, and `thrm` against `thrm_flat` / `tlstm` / `b3` within v2. If `thrm` gains from v2 and B3 doesn't, then data was holding the hierarchy back. If nothing gains, the limit is elsewhere: the 4 s horizon's inherent uncertainty, or the SkillCorner data (broadcast tracking, 35% of player targets masked) not matching the DFL validation match. Analyse with `HTF_DATA_ROOT` set to v2: `python3 -m analysis.hrm_analysis --run runs/colab_v2/cand_thrm_hrm_s0`.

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
