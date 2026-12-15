# HRM analysis: `runs/colab_v2/cand_thrm2_hrm_s1`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.555 m and ball by +1.422 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.324 m and ball by +2.808 m -> used.
- **iteration:** z_L changes 15.1% per step in the last steps (first: 37.0%); z_H 35.2% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.47 of a random pair's distance, team-pooled z_L 0.45 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 1 of 9 team, ball and phase probes (ball: displacement 4 s). Largest margin: +0.024 (ball: displacement 4 s).
- **low-level attention:** self 33%, teammates 32%, opponents 33%, ball 2%; agents within 10 m get 1.9x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.827 | +0.000 | 7.33 | +0.00 | 2.037 | 1.643 |
| high=shuffle | 2.382 | +0.555 | 8.75 | +1.42 | 2.769 | 2.043 |
| high=zero | 4.490 | +2.663 | 11.01 | +3.68 | 4.595 | 4.398 |
| no interaction | 2.151 | +0.324 | 10.14 | +2.81 | 2.351 | 1.975 |
| no edge_bias | 1.938 | +0.111 | 7.52 | +0.19 | 2.139 | 1.762 |
| no pool | 3.513 | +1.686 | 9.97 | +2.64 | 3.476 | 3.545 |
| no context | 1.855 | +0.028 | 7.58 | +0.25 | 2.069 | 1.668 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.370, 0.196, 0.143, 0.127, 0.669, 0.470, 0.323, 0.202, 0.138, 0.442, 0.358, 0.234, 0.193, 0.179, 0.292, 0.242, 0.234, 0.236, 0.242, 0.475, 0.397, 0.330, 0.254, 0.194, 0.375, 0.286, 0.204, 0.157, 0.125, 0.209, 0.152, 0.119, 0.102, 0.094, 0.187, 0.153, 0.135, 0.127
- z_H per high-level update: 0.858, 0.508, 0.536, 0.631, 0.395, 0.308
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 32.9% | 31.8% | 32.9% | 2.4% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 9.3% | 15.2% | 23.3% | 16.5% | 2.7% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.472
- HRM low level z_L (team means): 0.450
- HRM encoder x (team means): 0.266

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.960 |  |  | 0.979 |  | 0.976 |
| team in possession | spread now | 0.121 |  |  | 0.469 |  | 0.308 |
| team in possession | displacement 4 s | 0.675 |  |  | 0.633 |  | 0.694 |
| team out of possession | velocity now | 0.965 |  |  | 0.978 |  | 0.982 |
| team out of possession | spread now | 0.367 |  |  | 0.469 |  | 0.526 |
| team out of possession | displacement 4 s | 0.656 |  |  | 0.587 |  | 0.658 |
| ball | velocity now | 0.892 |  |  | 0.851 |  | 0.923 |
| ball | displacement 4 s | 0.289 |  |  | 0.261 |  | 0.265 |
| individual players | speed now |  |  | 0.852 |  | 0.835 |  |
| individual players | distance to ball now |  |  | 0.958 |  | 0.918 |  |
| individual players | displacement 4 s |  |  | 0.510 |  | 0.554 |  |
| window | transition (AUC) |  | 0.832 |  | 0.812 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
