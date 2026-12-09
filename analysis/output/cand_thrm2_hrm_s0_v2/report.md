# HRM analysis: `runs/colab_v2/cand_thrm2_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.532 m and ball by +1.601 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.248 m and ball by +2.390 m -> used.
- **iteration:** z_L changes 11.7% per step in the last steps (first: 43.4%); z_H 33.3% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.48 of a random pair's distance, team-pooled z_L 0.46 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 1 of 9 team, ball and phase probes (team out of possession: displacement 4 s). Largest margin: +0.044 (team out of possession: displacement 4 s).
- **low-level attention:** self 32%, teammates 30%, opponents 38%, ball 1%; agents within 10 m get 2.2x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.879 | +0.000 | 7.53 | +0.00 | 2.092 | 1.692 |
| high=shuffle | 2.411 | +0.532 | 9.13 | +1.60 | 2.773 | 2.093 |
| high=zero | 5.496 | +3.617 | 11.28 | +3.75 | 5.190 | 5.765 |
| no interaction | 2.127 | +0.248 | 9.92 | +2.39 | 2.360 | 1.922 |
| no edge_bias | 1.927 | +0.048 | 7.57 | +0.04 | 2.138 | 1.742 |
| no pool | 4.387 | +2.509 | 10.29 | +2.76 | 4.495 | 4.294 |
| no context | 1.893 | +0.015 | 7.74 | +0.21 | 2.106 | 1.707 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.434, 0.190, 0.134, 0.113, 0.621, 0.480, 0.304, 0.187, 0.120, 0.463, 0.410, 0.239, 0.185, 0.162, 0.315, 0.249, 0.220, 0.216, 0.219, 0.598, 0.442, 0.325, 0.207, 0.149, 0.388, 0.255, 0.175, 0.125, 0.095, 0.211, 0.147, 0.102, 0.081, 0.068, 0.165, 0.125, 0.097, 0.083
- z_H per high-level update: 0.876, 0.590, 0.553, 0.608, 0.374, 0.291
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 31.6% | 29.7% | 37.8% | 0.9% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 10.9% | 17.7% | 25.5% | 13.1% | 1.2% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.481
- HRM low level z_L (team means): 0.455
- HRM encoder x (team means): 0.266

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.969 |  |  | 0.982 |  | 0.980 |
| team in possession | spread now | 0.024 |  |  | 0.403 |  | 0.189 |
| team in possession | displacement 4 s | 0.695 |  |  | 0.634 |  | 0.690 |
| team out of possession | velocity now | 0.975 |  |  | 0.983 |  | 0.983 |
| team out of possession | spread now | 0.369 |  |  | 0.566 |  | 0.473 |
| team out of possession | displacement 4 s | 0.681 |  |  | 0.526 |  | 0.636 |
| ball | velocity now | 0.916 |  |  | 0.852 |  | 0.937 |
| ball | displacement 4 s | 0.316 |  |  | 0.258 |  | 0.297 |
| individual players | speed now |  |  | 0.823 |  | 0.845 |  |
| individual players | distance to ball now |  |  | 0.958 |  | 0.934 |  |
| individual players | displacement 4 s |  |  | 0.519 |  | 0.557 |  |
| window | transition (AUC) |  | 0.818 |  | 0.820 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
