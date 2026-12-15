# HRM analysis: `runs/colab_v2/cand_thrm2_flat_hrm_s2`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +2.725 m and ball by +3.256 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.420 m and ball by +1.802 m -> used.
- **iteration:** z_L changes 16.4% per step in the last steps (first: 99.1%); z_H 13.9% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.49 of a random pair's distance, team-pooled z_L 0.46 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 0 of 9 team, ball and phase probes. Largest margin: +0.016 (window: transition (AUC)).
- **low-level attention:** self 38%, teammates 29%, opponents 32%, ball 2%; agents within 10 m get 2.4x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.819 | +0.000 | 7.19 | +0.00 | 2.021 | 1.641 |
| high=shuffle | 4.544 | +2.725 | 10.44 | +3.26 | 4.772 | 4.343 |
| high=zero | 4.218 | +2.399 | 9.73 | +2.54 | 4.723 | 3.775 |
| no interaction | 2.239 | +0.420 | 8.99 | +1.80 | 2.553 | 1.963 |
| no edge_bias | 1.950 | +0.132 | 7.44 | +0.25 | 2.129 | 1.793 |
| no pool | 3.600 | +1.781 | 9.73 | +2.55 | 3.742 | 3.474 |
| no context | 1.845 | +0.027 | 7.46 | +0.27 | 2.054 | 1.662 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.991, 0.794, 0.836, 1.301, 0.941, 0.896, 0.611, 0.539, 0.495, 0.497, 0.428, 0.335, 0.327, 0.331, 0.357, 0.331, 0.270, 0.265, 0.466, 0.885, 0.576, 0.512, 0.375, 0.299, 0.256, 0.230, 0.215, 0.200, 0.183, 0.170, 0.160, 0.151, 0.142, 0.137, 0.139, 0.149, 0.171, 0.198
- z_H per high-level update: 0.606, 0.596, 0.599, 0.819, 0.629, 0.530, 0.612, 0.537, 0.486, 0.402, 0.438, 0.432, 0.383, 0.346, 0.364, 0.325, 0.293, 0.324, 0.641, 0.491, 0.392, 0.333, 0.298, 0.258, 0.232, 0.208, 0.188, 0.176, 0.166, 0.154, 0.142, 0.133, 0.128, 0.128, 0.129, 0.131, 0.136, 0.143
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 37.8% | 28.7% | 31.9% | 1.7% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 12.1% | 18.1% | 22.8% | 8.8% | 0.5% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.490
- HRM low level z_L (team means): 0.463
- HRM encoder x (team means): 0.278

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.935 |  |  | 0.980 |  | 0.970 |
| team in possession | spread now | 0.203 |  |  | 0.515 |  | 0.265 |
| team in possession | displacement 4 s | 0.664 |  |  | 0.636 |  | 0.687 |
| team out of possession | velocity now | 0.948 |  |  | 0.984 |  | 0.975 |
| team out of possession | spread now | 0.409 |  |  | 0.690 |  | 0.548 |
| team out of possession | displacement 4 s | 0.648 |  |  | 0.608 |  | 0.663 |
| ball | velocity now | 0.916 |  |  | 0.849 |  | 0.922 |
| ball | displacement 4 s | 0.272 |  |  | 0.262 |  | 0.278 |
| individual players | speed now |  |  | 0.874 |  | 0.807 |  |
| individual players | distance to ball now |  |  | 0.962 |  | 0.905 |  |
| individual players | displacement 4 s |  |  | 0.517 |  | 0.550 |  |
| window | transition (AUC) |  | 0.821 |  | 0.805 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
