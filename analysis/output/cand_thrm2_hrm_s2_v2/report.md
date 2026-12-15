# HRM analysis: `runs/colab_v2/cand_thrm2_hrm_s2`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.491 m and ball by +1.433 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.478 m and ball by +1.979 m -> used.
- **iteration:** z_L changes 14.8% per step in the last steps (first: 39.8%); z_H 37.3% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.48 of a random pair's distance, team-pooled z_L 0.44 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 0 of 9 team, ball and phase probes. Largest margin: +0.000 (ball: displacement 4 s).
- **low-level attention:** self 33%, teammates 32%, opponents 33%, ball 2%; agents within 10 m get 2.0x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.818 | +0.000 | 7.33 | +0.00 | 2.030 | 1.633 |
| high=shuffle | 2.309 | +0.491 | 8.76 | +1.43 | 2.692 | 1.973 |
| high=zero | 4.190 | +2.371 | 10.43 | +3.10 | 4.347 | 4.052 |
| no interaction | 2.296 | +0.478 | 9.31 | +1.98 | 2.530 | 2.092 |
| no edge_bias | 1.948 | +0.129 | 7.62 | +0.29 | 2.151 | 1.769 |
| no pool | 3.642 | +1.824 | 10.00 | +2.67 | 3.802 | 3.502 |
| no context | 1.834 | +0.015 | 7.54 | +0.21 | 2.055 | 1.640 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.398, 0.212, 0.162, 0.142, 0.663, 0.517, 0.334, 0.220, 0.153, 0.401, 0.303, 0.205, 0.171, 0.157, 0.268, 0.235, 0.224, 0.227, 0.235, 0.490, 0.372, 0.299, 0.233, 0.181, 0.394, 0.291, 0.212, 0.164, 0.134, 0.234, 0.173, 0.137, 0.115, 0.104, 0.192, 0.154, 0.129, 0.118
- z_H per high-level update: 0.785, 0.483, 0.548, 0.604, 0.415, 0.332
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 33.3% | 31.6% | 33.0% | 2.1% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 10.1% | 15.8% | 22.3% | 15.5% | 3.0% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.479
- HRM low level z_L (team means): 0.444
- HRM encoder x (team means): 0.274

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.950 |  |  | 0.983 |  | 0.970 |
| team in possession | spread now | 0.095 |  |  | 0.379 |  | 0.297 |
| team in possession | displacement 4 s | 0.673 |  |  | 0.639 |  | 0.702 |
| team out of possession | velocity now | 0.955 |  |  | 0.985 |  | 0.976 |
| team out of possession | spread now | 0.415 |  |  | 0.683 |  | 0.524 |
| team out of possession | displacement 4 s | 0.653 |  |  | 0.599 |  | 0.672 |
| ball | velocity now | 0.855 |  |  | 0.849 |  | 0.906 |
| ball | displacement 4 s | 0.272 |  |  | 0.272 |  | 0.261 |
| individual players | speed now |  |  | 0.862 |  | 0.831 |  |
| individual players | distance to ball now |  |  | 0.952 |  | 0.898 |  |
| individual players | displacement 4 s |  |  | 0.512 |  | 0.558 |  |
| window | transition (AUC) |  | 0.813 |  | 0.819 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
