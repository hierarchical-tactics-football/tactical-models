# HRM analysis: `runs/colab_v2/cand_thrm2_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.560 m and ball by +1.591 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.278 m and ball by +2.086 m -> used.
- **iteration:** z_L changes 14.5% per step in the last steps (first: 48.3%); z_H 34.3% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.48 of a random pair's distance, team-pooled z_L 0.45 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 1 of 9 team, ball and phase probes (ball: displacement 4 s). Largest margin: +0.023 (ball: displacement 4 s).
- **low-level attention:** self 31%, teammates 28%, opponents 40%, ball 1%; agents within 10 m get 2.3x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.819 | +0.000 | 7.23 | +0.00 | 2.037 | 1.628 |
| high=shuffle | 2.380 | +0.560 | 8.82 | +1.59 | 2.787 | 2.022 |
| high=zero | 5.403 | +3.584 | 11.71 | +4.48 | 5.322 | 5.474 |
| no interaction | 2.097 | +0.278 | 9.32 | +2.09 | 2.332 | 1.892 |
| no edge_bias | 1.921 | +0.102 | 7.45 | +0.21 | 2.134 | 1.734 |
| no pool | 4.324 | +2.505 | 10.20 | +2.97 | 4.315 | 4.332 |
| no context | 1.842 | +0.023 | 7.40 | +0.16 | 2.079 | 1.634 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.483, 0.253, 0.186, 0.151, 0.584, 0.454, 0.317, 0.215, 0.153, 0.460, 0.375, 0.231, 0.184, 0.164, 0.285, 0.240, 0.219, 0.219, 0.225, 0.537, 0.431, 0.346, 0.251, 0.193, 0.350, 0.257, 0.187, 0.141, 0.114, 0.217, 0.170, 0.128, 0.107, 0.097, 0.183, 0.152, 0.128, 0.117
- z_H per high-level update: 0.835, 0.507, 0.516, 0.556, 0.384, 0.302
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 30.9% | 27.5% | 40.1% | 1.5% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 12.0% | 17.7% | 24.3% | 13.5% | 1.6% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.483
- HRM low level z_L (team means): 0.452
- HRM encoder x (team means): 0.269

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.953 |  |  | 0.980 |  | 0.979 |
| team in possession | spread now | 0.124 |  |  | 0.385 |  | 0.277 |
| team in possession | displacement 4 s | 0.670 |  |  | 0.627 |  | 0.665 |
| team out of possession | velocity now | 0.960 |  |  | 0.984 |  | 0.979 |
| team out of possession | spread now | 0.303 |  |  | 0.564 |  | 0.500 |
| team out of possession | displacement 4 s | 0.642 |  |  | 0.569 |  | 0.631 |
| ball | velocity now | 0.868 |  |  | 0.852 |  | 0.914 |
| ball | displacement 4 s | 0.287 |  |  | 0.260 |  | 0.264 |
| individual players | speed now |  |  | 0.844 |  | 0.828 |  |
| individual players | distance to ball now |  |  | 0.958 |  | 0.910 |  |
| individual players | displacement 4 s |  |  | 0.519 |  | 0.553 |  |
| window | transition (AUC) |  | 0.803 |  | 0.816 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
