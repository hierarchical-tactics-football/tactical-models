# Architecture search: plan

Status (2026-11-24): **code written and smoke-tested; no real search has been run yet.** To run it, follow the runbook in §0. The root [plan.md](../plan.md) tracks the repo's status, and [findings.md](../findings.md) has the results this plan builds on.

## Why a search, and the caution
With 3 seeds, B3, the LSTM core and HRM tie on players (1.85–1.87 ± 0.02 m ADE@4s), and train ≈ val. The only consistent gain so far is HRM + history on the ball (7.63 vs 7.90 m), and the matching B3 + history control showed no gain at 18 epochs. We now want to search over the shared architecture and over HRM's module sizes, not only test changes one at a time.

**Caution:** the effects we're looking for are close to seed noise (±0.02 m on players, ±0.1–0.3 m on the ball), and short runs have misled us before (at 16 epochs, HRM's "ball gain" was only faster convergence). The design below is built around that. It sets rung lengths from data, compares only within a rung, and confirms on fresh seeds before anything counts.

## 0. Runbook: how to configure and run the search
Assumes PR #4's queue (`scripts/queue.sh`) has finished and its `runs/*_full` folders are on the machine that will run the search. Run everything from the repo root. Each command can be re-run to resume.

**1. Set up** (`pip install -r requirements.txt`; the repo cloned next to `data-pipeline`). Check: `python3 tests/test_models.py && python3 tests/test_nas.py`.

**2. Choose the short-run lengths (E1, E2) from data:**
```
python3 -m nas.analyze fidelity --glob "runs/*_full/history.json"
```
It prints the rank correlation between "best f after k epochs" and "best f at the end", and suggests `--rungs E1,E2` (the smallest k with rho ≥ 0.7 and ≥ 0.85). If it says no k qualifies, don't run the search as planned: shrink the space (drop knobs in `nas/space.py`) or increase the rungs. With under 5 finished runs it refuses to answer.

**3. Smoke test on the machine that will run it (about 3 min; delete afterwards):**
```
python3 -m nas.search --stage A --rungs 1,2 --full-epochs 3 --children 4 --population 3 --max-steps 4 --limit-train 512 --limit-val 256 --root nas/runs/smoke
rm -rf nas/runs/smoke
```
To test resuming, press Ctrl-C part-way and re-run the same command first.

**4. See what a stage would start with, without training:** add `--dry-run` to any stage command. It prints the initial population with parameter counts.

**5. Stage A: the shared encoder, decoder and training settings, scored on all cores:**
```
bash nas/run.sh --stage A --rungs E1,E2 --budget-hours 10
python3 -m nas.analyze leaderboard --root nas/runs/A
python3 -m nas.analyze best --root nas/runs/A          # writes nas/runs/A/best.json
```
Stage A trains B3 and HRM for every child (the LSTM only at the last rung). Rough time with E1,E2 = 15,30 at about 30 s/epoch on Inayah's Mac: **about 15 h**. `--budget-hours` stops cleanly after the current epoch; run the same command next night. To cut the cost, lower `--children` (default 40; it can be raised on resume).
Check `best` says "rung 3". If only rung 1 or 2 has finished, the winner is provisional.

**6. Stage B: HRM's module sizes, and the equal-budget LSTM search, both on top of the Stage A winner:**
```
bash nas/run.sh --stage B    --rungs E1,E2 --base nas/runs/A/best.json --budget-hours 10     # about 8 h
bash nas/run.sh --stage lstm --rungs E1,E2 --base nas/runs/A/best.json                       # about 2 h, 8 genomes then stops
python3 -m nas.analyze best --root nas/runs/B
python3 -m nas.analyze best --root nas/runs/lstm
```

**7. Confirm on fresh seeds** (not written yet; planned `nas/confirm.py`): re-train the top 2 genomes per stage for the 3 cores with seeds 10, 11, 12 on the full schedule, and compare against the 3-seed references in findings.md. The gate is players ≥ 0.04 m or ball ≥ 0.2 m, with no regression on the other.

**8. Report:** record leaderboards and the confirmation in findings.md. If a size wins, agree with Inayah on folding the `ResizedHRMCore` knobs into `htf/models/cores.py`, then re-run the 3-seed comparison there.

**On Colab:** open `nas/colab.ipynb`, set STAGE, RUNGS, BASE and BUDGET_HOURS in the first cell, and run all cells. The ledger and checkpoints live on Drive (`/content/drive/MyDrive/htf-nas/<stage>`), so after a disconnect, re-running the notebook resumes. Keep `BUDGET_HOURS` below the session limit. Use the same STAGE/RUNGS/BASE every time, since the search refuses to resume if its settings changed (except `--children`, `--budget-hours` and `--device`).

**Settings that must not change between resumes:** stage, rungs, population, tournament, promote fraction, seed, parameter cap, base genome. A mismatch stops with a message naming the setting; start a new `--root` to change it.

## 1. Goal and success criteria
- **Primary target:** one *shared* setting (encoder, decoder, training) that improves B3, the LSTM core and HRM over their own 3-seed references.
- **Fallback target:** the shared setting plus *HRM-specific* sizes, under which HRM beats the other cores by more than the gate.
- **Gate** (findings.md): players ≥ 0.04 m or ball ≥ 0.2 m better, with no regression beyond noise on the other, holding as a mean over 3 fresh seeds.

## 2. Fitness
- Per model: **f = ½ (player ADE@4s / 1.85 + ball ADE@4s / 7.90)** on `val`, at the epoch with the lowest f. The denominators are B3's 3-seed means, so a 1% gain on players counts the same as a 1% gain on the ball. Lower is better; B3 ≈ 1.00.
- **Stage A (shared):** f_A = mean of f over the cores evaluated + max(0, worst regression of any core against its own reference). The penalty enforces "better for all cores" without requiring equal gains.
- **Stage B (HRM sizes):** f_B = HRM's f.
- **Parameter cap:** reject candidates over 1.5 M parameters (HRM is 791k today). Log parameters and s/epoch for every candidate: B4 must match the core's parameter count, so the chosen size sets B4's size.

## 3. Search space
### Stage A: shared, applies to every core
| knob | values | where it lives |
|---|---|---|
| width d | 96, 128, 192 | `build_model(d)` |
| GAT layers | 1, 2, 3 | `GraphEncoder(n_layers)` |
| pair width d_pair | 32, 64, 128 | `GraphEncoder(d_pair)` |
| dropout | 0, 0.1 | `GraphEncoder(dropout)` |
| temporal read | off, on | `GraphEncoder(temporal_read)` (PR #4) |
| match context in x̃ | off, on | `GraphEncoder(context)` (PR #4) |
| decoder hidden × depth | {128, 256} × {2, 3} | `Decoder(d_hidden)`; depth is **new** |
| learning rate | log-uniform 1e-4 to 1e-3 | train.py `--lr` |
| weight decay | 0, 0.01, 0.05 | train.py `--weight-decay` |
| LR schedule | none, cosine | train.py `--lr-schedule` (PR #4) |

### Stage B: HRM's high- and low-level modules, on top of Stage A's best shared setting
| knob | values | change needed in `HRMCore` |
|---|---|---|
| high-level width d_H | 64, 128, 256 | **new**: linear maps between d_L and d_H for B(z_H), P(z_L), c and the history read; identity when d_H = d_L |
| f_L blocks, f_H blocks | 1, 2, 3 each | **new**: a stack of `HRMBlock`s instead of one |
| f_L heads, f_H heads | 2, 4, 8 | `HRMBlock(heads)`, separate per module (**new**) |
| SwiGLU expansion, L and H | 2, 8/3, 4 | `SwiGLU(expansion)`, passed through (**new**) |
| cycles N_c × steps T | {1, 2, 3} × {2, 4, 6} | `--cycles`, `--t-steps` (PR #4) |
| segments M | 1, 2, 4 | `--segments` |
| one-step gradient | off, on | `--one-step-grad` |
| slot history | off, on | `--history` |

The low-level width d_L stays equal to the shared d from Stage A, because z_L adds x̃ directly. **Defaults must reproduce today's HRM exactly, with the same state-dict keys,** so existing checkpoints keep loading.

### Fairness control: an LSTM search with the same budget
The LSTM core gets its own Stage B over layers (1, 2, 3) and hidden width (128, 192, 256; **new**, with a projection to d), with the same number of evaluations as HRM's. Otherwise the report would compare a tuned HRM with an untuned LSTM. B3 has no core to size; it gets Stage A only.

### Not in the search
- **Number of levels** and **per-agent high-level states**: these are proposal ablations A1 (no hierarchy) and A4 (per-agent z_H). They stay with their owner, and changing them here would blur those ablations.
- Anything that reads `test` or `metrica`.

## 4. Algorithm: aging evolution with successive-halving fidelity
Regularized ("aging") evolution (Real et al., 2019). It's simple, tolerates noisy fitness (members are retired by age, so a lucky score can't stay in the population forever), and resumes cleanly from a log.

1. **Initial population:** P = 12 genomes, sampled at random with stratification so each knob's values all appear.
2. **Each generation:** sample a tournament of S = 4 from the population, take the one with the lowest fitness as parent, and mutate one knob. With 80% probability, move it one step to a neighbouring value; with 20%, re-sample it uniformly. Skip children already evaluated (genome hash) or over the parameter cap. Evaluate the child at rung 1, add it, and retire the oldest member.
3. **Fidelity rungs (successive halving):**
   - rung 1: E1 epochs for every child;
   - rung 2: the top third of rung-1 results, continued from their checkpoint to E2 epochs;
   - rung 3: the top third of rung 2, continued to the full schedule (60 epochs, patience 8).

   Compare fitness only within the same rung. Run promotions as they become due, ahead of new children.
4. **Choose E1 and E2 from data before the search starts.** `analyze.py` computes the Spearman rank correlation between best-so-far f at epoch k and the final f across every existing `runs/*/history.json`. That's 15+ runs once the PR #4 queue finishes. Pick E1 = the smallest k with ρ ≥ 0.7 and E2 = the smallest with ρ ≥ 0.85. Expected range: 10–25 epochs. If no k below 30 reaches 0.7, short-run screening is unreliable on this data. In that case, stop and shrink the search space instead of searching on noise.
5. **Which cores score in each stage:**
   - Stage A: rungs 1–2 score B3 and HRM (B3 is the cheapest; HRM is the target). Rung 3 adds the LSTM.
   - Stage B: HRM only. The LSTM control runs as a separate search with the same budget.
6. **Budget per stage on Inayah's Mac** (~25–32 s/epoch): about 40 children at rung 1, 13 at rung 2 and 4 at rung 3. That's about 8–10 h, one night per stage. On Colab (CUDA), widen the population and child count instead of adding rungs.
7. **Confirmation:** re-run the top 2 per stage with **fresh seeds 10, 11, 12**, never used during the search, to limit selection bias from searching on one `val` match. Report mean ± std against the 3-seed references. A result counts only if it clears the gate. `test` is not touched.

## 5. Pause, resume, and running on Colab
- **Ledger:** append-only `nas/runs/<stage>/ledger.jsonl`, one JSON line per event: child created (genome, hash, parent, seed), epoch finished (metrics), rung finished, promoted, retired. The population and the queue of pending promotions are rebuilt from the ledger at start-up. The ledger is the only search state.
- **Checkpoints:** each candidate has its own directory with `last.pt` (model, optimizer, scheduler, RNG states, epoch, best f), written every epoch and replaced atomically (write to a temp file, then rename). On resume, unfinished candidates continue before any new ones start, so an interruption costs at most one epoch.
- **Determinism:** each child's training seed = hash(genome) ⊕ search seed. A restarted child repeats the same run.
- **Portability:** `--root` sets where the ledger and checkpoints live (a Google Drive folder on Colab). Device auto-detection: cuda → mps → cpu. On macOS, a wrapper runs the search under `caffeinate`. `--budget-hours` stops cleanly after the current epoch.
- **Colab:** `nas/colab.ipynb` mounts Drive (for the ledger and checkpoints), clones this repo and data-pipeline side by side, and runs `python3 -m nas.search ... --root /content/drive/...`. The processed `.npz` files are already tracked in data-pipeline, so no data goes to Drive. If the repos are private, the clone needs a GitHub token: paste it into the cell when you run it, and never save it in the notebook.
- **Resuming is the same command.** There is no `--resume` flag: if `<root>/ledger.jsonl` exists, the search continues from it. The settings must match the ledger, except `--children` (raise it to extend a search), `--budget-hours` and `--device`.

## 6. Code (written 2026-11-23)
```
nas/
  plan.md            this file
  resized_hrm.py     ResizedHRMCore: HRMCore + d_H, blocks/heads/SwiGLU expansion per module
  resized_modules.py ResizedLSTMCore (hidden width) and DeepDecoder (depth)
  space.py           knobs per stage, DEFAULT (= today's model), sample/stratified/mutate/hash, build(genome, core)
  evaluate.py        train_trial: one (genome, core) to an epoch, checkpoint every epoch, exact resume; fitness f
  ledger.py          append-only ledger.jsonl and the state rebuilt from it
  search.py          aging evolution + rungs: python3 -m nas.search --stage {A,B,lstm} --rungs E1,E2 [--dry-run]
  analyze.py         python3 -m nas.analyze {fidelity | leaderboard --root R | best --root R}
  run.sh             the search under caffeinate (macOS)
  colab.ipynb        Drive + clone + resume
  runs/              gitignored (covered by `runs/` in .gitignore)
tests/test_nas.py    resized modules = originals at defaults; non-default genomes (shape, equivariance,
                     masking); space; scheduler + crash/resume with a fake trainer; exact trial resume
```
**Nothing under `htf/` changed.** The search uses its own copies of the HRM core, LSTM core and decoder, which match the originals exactly at default settings (checked in the tests, including a checkpoint conversion with `ResizedHRMCore.from_hrm_state_dict`), so PR #4 and Inayah's HRM code are untouched. If the search finds a better size, fold the winning knobs into `htf/models/` and re-run the 3-seed comparison there.

Implementation details that differ from §3–§5:
- The learning rate is searched on a grid (1e-4, 2e-4, 3e-4, 5e-4, 1e-3), so that step mutations and genome hashes work.
- Epochs are selected by f rather than by player ADE. Patience applies only at the last rung. The cosine schedule always spans 60 epochs, so a promoted trial continues exactly as if it had run straight through.
- Stage A's regression penalty compares each core with the *anchor* (child 0 = the base genome, always promoted) at the same rung, not with the full-schedule references. Comparing a short run with a converged reference would penalise every candidate.
- Stage lstm has only 9 genomes, and 8 fit the parameter cap. The search covers all 8 and then stops, which is a stronger search than HRM's.
- On resume, each epoch is reseeded from (trial seed, epoch). Resumed trials match uninterrupted ones exactly on CPU; on MPS or CUDA, kernels may differ slightly.

## 7. Order of work
1. Merge PR #4 and let Inayah's queue (`scripts/queue.sh`) finish. Its runs give the fidelity data, and may already settle temporal read and context.
2. `analyze.py`, fidelity check: fix E1 and E2, or shrink the space if short runs don't rank reliably.
3. ~~Model knobs + tests, `space.py`, `evaluate.py`, `search.py`~~ (done 2026-11-23). Before the first real stage, run a 2-minute smoke search on the target machine (Inayah's Mac or Colab): `python3 -m nas.search --stage A --rungs 1,2 --full-epochs 3 --children 3 --population 3 --max-steps 5 --limit-val 512 --root nas/runs/smoke`. Kill it once and re-run it, then delete `nas/runs/smoke`.
4. Stage A (one night) → Stage B and the LSTM control (one night each, or in parallel on two machines) → confirmation seeds.
5. Write findings.md and the report: the final architecture was searched, with these budgets; the baselines got the same search; and the resized B4.

## 8. Risks
- **Selection bias on a single `val` match.** Mitigated by fresh-seed confirmation, but the confirmation still runs on that same match. Consider rotating one train match into a search-val split if the selected models disagree with `val`.
- **Noise near the effect size:** the fidelity check and the gate are the safeguards. A null result ("no configuration clears the gate") is a valid finding to report.
- **Bigger HRM means bigger B4:** keep the parameter cap.
- **Colab** session limits and disconnects (handled by resume), and the **data licence** for Drive.
