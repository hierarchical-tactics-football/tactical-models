# HRM analysis: `runs/colab_v2/cand_thrm2_flat_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +2.221 m and ball by +2.649 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.374 m and ball by +1.974 m -> used.
- **iteration:** z_L changes 16.0% per step in the last steps (first: 99.7%); z_H 12.9% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.51 of a random pair's distance, team-pooled z_L 0.47 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 0 of 9 team, ball and phase probes. Largest margin: +0.012 (window: transition (AUC)).
- **low-level attention:** self 34%, teammates 24%, opponents 39%, ball 3%; agents within 10 m get 2.6x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.836 | +0.000 | 7.29 | +0.00 | 2.052 | 1.648 |
| high=shuffle | 4.057 | +2.221 | 9.94 | +2.65 | 4.317 | 3.829 |
| high=zero | 3.793 | +1.956 | 10.02 | +2.72 | 3.896 | 3.702 |
| no interaction | 2.210 | +0.374 | 9.26 | +1.97 | 2.472 | 1.980 |
| no edge_bias | 1.939 | +0.102 | 7.43 | +0.14 | 2.125 | 1.775 |
| no pool | 3.604 | +1.767 | 9.69 | +2.40 | 3.646 | 3.567 |
| no context | 1.858 | +0.022 | 7.44 | +0.15 | 2.082 | 1.662 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.997, 0.759, 0.575, 0.729, 0.659, 0.574, 0.495, 0.479, 0.479, 0.484, 0.421, 0.375, 0.343, 0.346, 0.362, 0.345, 0.292, 0.281, 0.451, 0.857, 0.581, 0.470, 0.363, 0.300, 0.257, 0.235, 0.222, 0.200, 0.179, 0.166, 0.157, 0.151, 0.150, 0.149, 0.147, 0.151, 0.162, 0.179
- z_H per high-level update: 0.477, 0.741, 0.596, 0.610, 0.563, 0.586, 0.591, 0.523, 0.455, 0.442, 0.424, 0.381, 0.376, 0.378, 0.379, 0.352, 0.326, 0.364, 0.614, 0.482, 0.448, 0.388, 0.339, 0.282, 0.247, 0.222, 0.202, 0.184, 0.168, 0.156, 0.145, 0.138, 0.134, 0.131, 0.129, 0.127, 0.126, 0.131
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 34.1% | 24.1% | 39.2% | 2.6% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 14.3% | 18.8% | 22.4% | 9.8% | 0.6% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.514
- HRM low level z_L (team means): 0.467
- HRM encoder x (team means): 0.272

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.946 |  |  | 0.976 |  | 0.971 |
| team in possession | spread now | 0.127 |  |  | 0.245 |  | 0.247 |
| team in possession | displacement 4 s | 0.668 |  |  | 0.645 |  | 0.693 |
| team out of possession | velocity now | 0.957 |  |  | 0.983 |  | 0.974 |
| team out of possession | spread now | 0.361 |  |  | 0.608 |  | 0.468 |
| team out of possession | displacement 4 s | 0.665 |  |  | 0.602 |  | 0.670 |
| ball | velocity now | 0.933 |  |  | 0.853 |  | 0.924 |
| ball | displacement 4 s | 0.275 |  |  | 0.267 |  | 0.263 |
| individual players | speed now |  |  | 0.851 |  | 0.817 |  |
| individual players | distance to ball now |  |  | 0.954 |  | 0.914 |  |
| individual players | displacement 4 s |  |  | 0.518 |  | 0.548 |  |
| window | transition (AUC) |  | 0.827 |  | 0.816 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
