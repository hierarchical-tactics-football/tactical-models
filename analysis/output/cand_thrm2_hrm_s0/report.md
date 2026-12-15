# HRM analysis: `runs/colab/cand_thrm2_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/exploratory-data-analysis/dfl_metrica`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `runs/b3_s0_long`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.710 m and ball by +1.676 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.434 m and ball by +1.877 m -> used.
- **iteration:** z_L changes 11.9% per step in the last steps (first: 36.6%); z_H 31.8% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.42 of a random pair's distance, team-pooled z_L 0.47 -> z_H is slower.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 0 of 9 team, ball and phase probes. Largest margin: +0.018 (window: transition (AUC)).
- **low-level attention:** self 21%, teammates 33%, opponents 41%, ball 4%; agents within 10 m get 1.8x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.949 | +0.000 | 7.96 | +0.00 | 2.165 | 1.760 |
| high=shuffle | 2.659 | +0.710 | 9.64 | +1.68 | 3.113 | 2.260 |
| high=zero | 3.796 | +1.847 | 10.72 | +2.75 | 3.755 | 3.832 |
| no interaction | 2.384 | +0.434 | 9.84 | +1.88 | 2.568 | 2.222 |
| no edge_bias | 2.015 | +0.066 | 8.13 | +0.17 | 2.235 | 1.822 |
| no pool | 3.500 | +1.551 | 9.66 | +1.69 | 3.447 | 3.548 |
| no context | 1.962 | +0.012 | 8.14 | +0.18 | 2.193 | 1.758 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.366, 0.197, 0.133, 0.111, 0.595, 0.397, 0.253, 0.164, 0.119, 0.457, 0.328, 0.238, 0.190, 0.155, 0.406, 0.273, 0.232, 0.218, 0.215, 0.588, 0.415, 0.293, 0.195, 0.137, 0.364, 0.226, 0.157, 0.117, 0.093, 0.195, 0.139, 0.108, 0.091, 0.082, 0.165, 0.123, 0.099, 0.087
- z_H per high-level update: 0.859, 0.611, 0.612, 0.562, 0.348, 0.287
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 21.2% | 33.3% | 41.4% | 4.1% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 8.2% | 14.5% | 25.8% | 22.3% | 7.9% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.420
- HRM low level z_L (team means): 0.474
- HRM encoder x (team means): 0.250
- B3 encoder x (team means): 0.290

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | B3 encoder x | B3 encoder x (mean) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.969 |  |  | 0.992 |  | 0.984 |  | 0.974 |
| team in possession | spread now | 0.731 |  |  | 0.825 |  | 0.895 |  | 0.849 |
| team in possession | displacement 4 s | 0.702 |  |  | 0.746 |  | 0.652 |  | 0.697 |
| team out of possession | velocity now | 0.973 |  |  | 0.994 |  | 0.985 |  | 0.979 |
| team out of possession | spread now | 0.742 |  |  | 0.803 |  | 0.911 |  | 0.822 |
| team out of possession | displacement 4 s | 0.700 |  |  | 0.734 |  | 0.624 |  | 0.690 |
| ball | velocity now | 0.860 |  |  | 0.950 |  | 0.806 |  | 0.891 |
| ball | displacement 4 s | 0.294 |  |  | 0.312 |  | 0.267 |  | 0.277 |
| individual players | speed now |  |  | 0.919 |  | 0.865 |  | 0.819 |  |
| individual players | distance to ball now |  |  | 0.867 |  | 0.895 |  | 0.873 |  |
| individual players | displacement 4 s |  |  | 0.634 |  | 0.530 |  | 0.551 |  |
| window | transition (AUC) |  | 0.826 |  | 0.804 |  | 0.807 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
