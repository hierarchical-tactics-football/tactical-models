# HRM analysis: `runs/colab_v2/cand_thrm2_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.492 m and ball by +1.420 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.319 m and ball by +2.265 m -> used.
- **iteration:** z_L changes 16.5% per step in the last steps (first: 46.8%); z_H 33.8% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.48 of a random pair's distance, team-pooled z_L 0.45 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 2 of 9 team, ball and phase probes (team out of possession: displacement 4 s; ball: displacement 4 s). Largest margin: +0.055 (team out of possession: displacement 4 s).
- **low-level attention:** self 31%, teammates 28%, opponents 39%, ball 1%; agents within 10 m get 2.3x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.835 | +0.000 | 7.48 | +0.00 | 2.047 | 1.649 |
| high=shuffle | 2.327 | +0.492 | 8.90 | +1.42 | 2.679 | 2.017 |
| high=zero | 6.081 | +4.246 | 11.79 | +4.31 | 5.861 | 6.274 |
| no interaction | 2.154 | +0.319 | 9.75 | +2.27 | 2.437 | 1.905 |
| no edge_bias | 1.914 | +0.079 | 7.55 | +0.07 | 2.118 | 1.734 |
| no pool | 4.174 | +2.339 | 10.31 | +2.82 | 4.294 | 4.069 |
| no context | 1.852 | +0.017 | 7.59 | +0.11 | 2.074 | 1.657 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.468, 0.232, 0.165, 0.136, 0.671, 0.518, 0.337, 0.207, 0.140, 0.432, 0.394, 0.241, 0.194, 0.176, 0.293, 0.244, 0.226, 0.223, 0.228, 0.532, 0.442, 0.335, 0.236, 0.177, 0.391, 0.279, 0.196, 0.144, 0.115, 0.220, 0.171, 0.133, 0.115, 0.107, 0.196, 0.168, 0.153, 0.141
- z_H per high-level update: 0.853, 0.532, 0.502, 0.579, 0.382, 0.295
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 31.4% | 28.1% | 39.1% | 1.4% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 11.7% | 17.8% | 24.4% | 13.1% | 1.6% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.484
- HRM low level z_L (team means): 0.449
- HRM encoder x (team means): 0.268

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.962 |  |  | 0.979 |  | 0.980 |
| team in possession | spread now | 0.151 |  |  | 0.279 |  | 0.182 |
| team in possession | displacement 4 s | 0.684 |  |  | 0.648 |  | 0.679 |
| team out of possession | velocity now | 0.963 |  |  | 0.985 |  | 0.979 |
| team out of possession | spread now | 0.363 |  |  | 0.543 |  | 0.452 |
| team out of possession | displacement 4 s | 0.664 |  |  | 0.580 |  | 0.608 |
| ball | velocity now | 0.896 |  |  | 0.853 |  | 0.922 |
| ball | displacement 4 s | 0.297 |  |  | 0.264 |  | 0.273 |
| individual players | speed now |  |  | 0.834 |  | 0.825 |  |
| individual players | distance to ball now |  |  | 0.963 |  | 0.917 |  |
| individual players | displacement 4 s |  |  | 0.521 |  | 0.553 |  |
| window | transition (AUC) |  | 0.817 |  | 0.815 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
