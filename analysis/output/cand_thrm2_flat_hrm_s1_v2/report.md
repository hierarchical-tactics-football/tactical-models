# HRM analysis: `runs/colab_v2/cand_thrm2_flat_hrm_s1`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +3.081 m and ball by +3.436 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.355 m and ball by +1.678 m -> used.
- **iteration:** z_L changes 12.9% per step in the last steps (first: 73.9%); z_H 9.0% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.47 of a random pair's distance, team-pooled z_L 0.46 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 1 of 9 team, ball and phase probes (ball: displacement 4 s). Largest margin: +0.021 (ball: displacement 4 s).
- **low-level attention:** self 38%, teammates 27%, opponents 33%, ball 2%; agents within 10 m get 2.4x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.821 | +0.000 | 7.22 | +0.00 | 2.039 | 1.629 |
| high=shuffle | 4.902 | +3.081 | 10.66 | +3.44 | 4.993 | 4.821 |
| high=zero | 4.947 | +3.126 | 10.50 | +3.28 | 4.613 | 5.241 |
| no interaction | 2.176 | +0.355 | 8.90 | +1.68 | 2.439 | 1.946 |
| no edge_bias | 1.926 | +0.105 | 8.01 | +0.79 | 2.130 | 1.747 |
| no pool | 3.372 | +1.551 | 9.76 | +2.53 | 3.340 | 3.400 |
| no context | 1.833 | +0.012 | 7.37 | +0.15 | 2.065 | 1.630 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.739, 0.526, 0.479, 1.063, 1.209, 0.829, 0.674, 0.512, 0.479, 0.463, 0.392, 0.402, 0.381, 0.360, 0.417, 0.377, 0.305, 0.293, 0.503, 0.812, 0.579, 0.408, 0.338, 0.285, 0.246, 0.219, 0.202, 0.186, 0.170, 0.155, 0.143, 0.133, 0.128, 0.126, 0.126, 0.127, 0.130, 0.134
- z_H per high-level update: 0.527, 0.463, 0.604, 1.049, 0.795, 0.909, 0.608, 0.602, 0.462, 0.446, 0.422, 0.378, 0.381, 0.387, 0.356, 0.326, 0.289, 0.331, 0.567, 0.417, 0.446, 0.352, 0.293, 0.260, 0.231, 0.202, 0.181, 0.165, 0.151, 0.136, 0.121, 0.108, 0.100, 0.095, 0.093, 0.091, 0.090, 0.090
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 38.1% | 27.2% | 33.1% | 1.6% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 12.8% | 18.5% | 22.1% | 8.1% | 0.4% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.474
- HRM low level z_L (team means): 0.460
- HRM encoder x (team means): 0.273

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.936 |  |  | 0.978 |  | 0.969 |
| team in possession | spread now | 0.205 |  |  | 0.518 |  | 0.387 |
| team in possession | displacement 4 s | 0.662 |  |  | 0.619 |  | 0.673 |
| team out of possession | velocity now | 0.945 |  |  | 0.984 |  | 0.972 |
| team out of possession | spread now | 0.356 |  |  | 0.586 |  | 0.421 |
| team out of possession | displacement 4 s | 0.648 |  |  | 0.582 |  | 0.651 |
| ball | velocity now | 0.929 |  |  | 0.853 |  | 0.919 |
| ball | displacement 4 s | 0.301 |  |  | 0.258 |  | 0.280 |
| individual players | speed now |  |  | 0.831 |  | 0.823 |  |
| individual players | distance to ball now |  |  | 0.951 |  | 0.911 |  |
| individual players | displacement 4 s |  |  | 0.512 |  | 0.543 |  |
| window | transition (AUC) |  | 0.824 |  | 0.811 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
