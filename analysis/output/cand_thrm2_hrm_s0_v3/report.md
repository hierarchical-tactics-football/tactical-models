# HRM analysis: `runs/colab_v3/cand_thrm2_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v3`. Split `val` (1597 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.960 m and ball by +2.035 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.359 m and ball by +2.258 m -> used.
- **iteration:** z_L changes 13.4% per step in the last steps (first: 46.9%); z_H 29.9% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.46 of a random pair's distance, team-pooled z_L 0.45 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 2 of 9 team, ball and phase probes (team in possession: displacement 4 s; window: transition (AUC)). Largest margin: +0.029 (window: transition (AUC)).
- **low-level attention:** self 26%, teammates 31%, opponents 42%, ball 1%; agents within 10 m get 2.3x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.808 | +0.000 | 7.27 | +0.00 | 2.021 | 1.645 |
| high=shuffle | 2.769 | +0.960 | 9.30 | +2.03 | 3.239 | 2.406 |
| high=zero | 4.207 | +2.399 | 10.28 | +3.01 | 4.582 | 3.918 |
| no interaction | 2.167 | +0.359 | 9.53 | +2.26 | 2.419 | 1.973 |
| no edge_bias | 1.919 | +0.110 | 7.56 | +0.29 | 2.119 | 1.764 |
| no pool | 4.784 | +2.975 | 10.45 | +3.18 | 5.286 | 4.397 |
| no context | 1.833 | +0.024 | 7.55 | +0.28 | 2.047 | 1.668 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.469, 0.209, 0.127, 0.094, 0.876, 0.719, 0.300, 0.157, 0.106, 0.736, 0.327, 0.182, 0.123, 0.092, 0.448, 0.283, 0.202, 0.154, 0.124, 0.429, 0.288, 0.200, 0.153, 0.129, 0.356, 0.237, 0.164, 0.132, 0.118, 0.389, 0.286, 0.186, 0.132, 0.109, 0.617, 0.538, 0.412, 0.289, 0.156, 0.371, 0.272, 0.185, 0.158, 0.153, 0.275, 0.226, 0.205, 0.205, 0.213, 0.469, 0.404, 0.339, 0.248, 0.185, 0.299, 0.234, 0.177, 0.141, 0.118, 0.186, 0.142, 0.117, 0.104, 0.097, 0.168, 0.136, 0.119, 0.110
- z_H per high-level update: 0.993, 1.006, 0.695, 0.691, 0.645, 0.694, 0.860, 0.503, 0.456, 0.440, 0.320, 0.278
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 26.3% | 30.8% | 41.6% | 1.3% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 10.1% | 17.3% | 27.9% | 16.6% | 1.9% |
| uniform spread | 3.4% | 8.7% | 26.6% | 43.4% | 13.4% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1366 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.465
- HRM low level z_L (team means): 0.454
- HRM encoder x (team means): 0.265

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.959 |  |  | 0.975 |  | 0.974 |
| team in possession | spread now | 0.006 |  |  | 0.217 |  | 0.239 |
| team in possession | displacement 4 s | 0.696 |  |  | 0.636 |  | 0.674 |
| team out of possession | velocity now | 0.970 |  |  | 0.985 |  | 0.980 |
| team out of possession | spread now | 0.422 |  |  | 0.619 |  | 0.530 |
| team out of possession | displacement 4 s | 0.677 |  |  | 0.638 |  | 0.674 |
| ball | velocity now | 0.901 |  |  | 0.855 |  | 0.919 |
| ball | displacement 4 s | 0.292 |  |  | 0.260 |  | 0.297 |
| individual players | speed now |  |  | 0.862 |  | 0.860 |  |
| individual players | distance to ball now |  |  | 0.963 |  | 0.937 |  |
| individual players | displacement 4 s |  |  | 0.521 |  | 0.556 |  |
| window | transition (AUC) |  | 0.830 |  | 0.801 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
