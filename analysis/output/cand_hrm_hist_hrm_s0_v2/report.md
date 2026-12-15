# HRM analysis: `runs/colab_v2/cand_hrm_hist_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.303 m and ball by +0.871 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.454 m and ball by +2.979 m -> used.
- **refinement segments 2+:** removing it changes player ADE@4s by -0.001 m and ball by +0.028 m -> not measurably used (within seed noise).
- **refinement:** segments 2+ move the forecast by 0.262, 0.065, 0.018 m and change its error by +0.001 m (players) / -0.028 m (ball) -> they don't improve it: refinement does no useful work.
- **iteration:** z_L changes 0.5% per step in the last steps (first: 36.8%); z_H 1.2% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.56 of a random pair's distance, team-pooled z_L 0.47 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 0 of 9 team, ball and phase probes. Largest margin: -0.004 (window: transition (AUC)).
- **low-level attention:** self 12%, teammates 36%, opponents 46%, ball 6%; agents within 10 m get 1.5x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.830 | +0.000 | 7.40 | +0.00 | 2.047 | 1.639 |
| high=shuffle | 2.133 | +0.303 | 8.27 | +0.87 | 2.418 | 1.883 |
| high=zero | 2.627 | +0.798 | 8.58 | +1.18 | 2.789 | 2.486 |
| no interaction | 2.283 | +0.454 | 10.38 | +2.98 | 2.505 | 2.089 |
| no edge_bias | 1.835 | +0.005 | 7.38 | -0.02 | 2.046 | 1.650 |
| no pool | 2.102 | +0.272 | 7.98 | +0.58 | 2.338 | 1.895 |
| no context | 1.842 | +0.012 | 7.53 | +0.12 | 2.069 | 1.643 |
| no history | 1.924 | +0.095 | 7.66 | +0.26 | 2.147 | 1.729 |
| steps=4 | 1.830 | +0.000 | 7.41 | +0.00 | 2.048 | 1.638 |
| segments=1 | 1.828 | -0.001 | 7.43 | +0.03 | 2.048 | 1.636 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.368, 0.191, 0.119, 0.256, 0.148, 0.096, 0.064, 0.070, 0.047, 0.033, 0.024, 0.028, 0.021, 0.015, 0.012, 0.015, 0.011, 0.009, 0.007, 0.010, 0.008, 0.006, 0.005, 0.007, 0.006, 0.005, 0.005, 0.006, 0.005, 0.005, 0.004
- z_H per high-level update: 0.171, 0.058, 0.031, 0.020, 0.015, 0.012, 0.011
- forecast movement between consecutive segments (m): 0.262, 0.065, 0.018

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 11.8% | 36.3% | 45.8% | 6.1% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 6.7% | 12.1% | 25.7% | 32.0% | 11.8% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.564
- HRM low level z_L (team means): 0.470
- HRM encoder x (team means): 0.351

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.939 |  |  | 0.990 |  | 0.979 |
| team in possession | spread now | 0.151 |  |  | 0.407 |  | 0.360 |
| team in possession | displacement 4 s | 0.693 |  |  | 0.699 |  | 0.730 |
| team out of possession | velocity now | 0.930 |  |  | 0.992 |  | 0.982 |
| team out of possession | spread now | 0.335 |  |  | 0.687 |  | 0.493 |
| team out of possession | displacement 4 s | 0.689 |  |  | 0.686 |  | 0.724 |
| ball | velocity now | 0.844 |  |  | 0.944 |  | 0.868 |
| ball | displacement 4 s | 0.346 |  |  | 0.241 |  | 0.358 |
| individual players | speed now |  |  | 0.899 |  | 0.844 |  |
| individual players | distance to ball now |  |  | 0.894 |  | 0.849 |  |
| individual players | displacement 4 s |  |  | 0.570 |  | 0.637 |  |
| window | transition (AUC) |  | 0.828 |  | 0.832 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
