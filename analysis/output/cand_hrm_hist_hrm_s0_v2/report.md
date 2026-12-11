# HRM analysis: `runs/colab_v2/cand_hrm_hist_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/dataset-expansion/v2`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `none`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.216 m and ball by +0.691 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.420 m and ball by +2.611 m -> used.
- **refinement segments 2+:** removing it changes player ADE@4s by +0.006 m and ball by +0.060 m -> not measurably used (within seed noise).
- **refinement:** segments 2+ move the forecast by 0.221, 0.047, 0.011 m and change its error by -0.006 m (players) / -0.060 m (ball) -> they don't improve it: refinement does no useful work.
- **iteration:** z_L changes 0.2% per step in the last steps (first: 33.7%); z_H 0.5% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.56 of a random pair's distance, team-pooled z_L 0.45 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 0 of 9 team, ball and phase probes. Largest margin: -0.003 (window: transition (AUC)).
- **low-level attention:** self 12%, teammates 36%, opponents 46%, ball 6%; agents within 10 m get 1.5x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.841 | +0.000 | 7.42 | +0.00 | 2.062 | 1.647 |
| high=shuffle | 2.057 | +0.216 | 8.12 | +0.69 | 2.324 | 1.824 |
| high=zero | 2.653 | +0.812 | 8.45 | +1.03 | 2.823 | 2.504 |
| no interaction | 2.262 | +0.420 | 10.04 | +2.61 | 2.488 | 2.063 |
| no edge_bias | 1.845 | +0.004 | 7.42 | -0.00 | 2.065 | 1.652 |
| no pool | 2.025 | +0.183 | 7.89 | +0.46 | 2.247 | 1.830 |
| no context | 1.846 | +0.005 | 7.59 | +0.16 | 2.075 | 1.645 |
| no history | 1.947 | +0.106 | 7.60 | +0.18 | 2.163 | 1.758 |
| steps=4 | 1.842 | +0.001 | 7.44 | +0.02 | 2.065 | 1.647 |
| segments=1 | 1.848 | +0.006 | 7.48 | +0.06 | 2.068 | 1.654 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.337, 0.179, 0.112, 0.254, 0.147, 0.095, 0.064, 0.063, 0.042, 0.029, 0.020, 0.022, 0.016, 0.011, 0.008, 0.009, 0.007, 0.005, 0.004, 0.005, 0.004, 0.003, 0.002, 0.003, 0.002, 0.002, 0.001, 0.002, 0.002, 0.001, 0.001
- z_H per high-level update: 0.149, 0.040, 0.019, 0.011, 0.007, 0.005, 0.005
- forecast movement between consecutive segments (m): 0.221, 0.047, 0.011

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 11.8% | 36.2% | 45.8% | 6.2% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 6.6% | 12.1% | 25.8% | 32.0% | 11.6% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.561
- HRM low level z_L (team means): 0.454
- HRM encoder x (team means): 0.346

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.948 |  |  | 0.989 |  | 0.978 |
| team in possession | spread now | 0.200 |  |  | 0.350 |  | 0.395 |
| team in possession | displacement 4 s | 0.707 |  |  | 0.700 |  | 0.734 |
| team out of possession | velocity now | 0.941 |  |  | 0.992 |  | 0.985 |
| team out of possession | spread now | 0.361 |  |  | 0.719 |  | 0.542 |
| team out of possession | displacement 4 s | 0.690 |  |  | 0.687 |  | 0.725 |
| ball | velocity now | 0.873 |  |  | 0.943 |  | 0.876 |
| ball | displacement 4 s | 0.349 |  |  | 0.240 |  | 0.366 |
| individual players | speed now |  |  | 0.896 |  | 0.847 |  |
| individual players | distance to ball now |  |  | 0.893 |  | 0.858 |  |
| individual players | displacement 4 s |  |  | 0.570 |  | 0.642 |  |
| window | transition (AUC) |  | 0.827 |  | 0.830 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
