# HRM analysis: `runs/cand_refine_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/exploratory-data-analysis/dfl_metrica`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `runs/b3_s0_long`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.401 m and ball by +2.110 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.269 m and ball by +1.355 m -> used.
- **refinement segments 2+:** removing it changes player ADE@4s by +0.000 m and ball by +0.013 m -> not measurably used (within seed noise).
- **refinement:** segments 2+ move the forecast by 0.054, 0.024, 0.023 m and change its error by -0.000 m (players) / -0.013 m (ball) -> they don't improve it: refinement does no useful work.
- **iteration:** z_L changes 0.9% per step in the last steps (first: 27.0%); z_H 3.7% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.32 of a random pair's distance, team-pooled z_L 0.35 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 1 of 9 team, ball and phase probes (window: transition (AUC)). Largest margin: +0.040 (window: transition (AUC)).
- **low-level attention:** self 5%, teammates 45%, opponents 49%, ball 2%; agents within 10 m get 0.9x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.897 | +0.000 | 7.96 | +0.00 | 2.104 | 1.716 |
| high=shuffle | 2.298 | +0.401 | 10.07 | +2.11 | 2.669 | 1.973 |
| high=zero | 3.269 | +1.372 | 9.96 | +1.99 | 3.410 | 3.146 |
| no interaction | 2.166 | +0.269 | 9.32 | +1.35 | 2.358 | 1.998 |
| no edge_bias | 1.901 | +0.004 | 8.00 | +0.04 | 2.110 | 1.717 |
| no pool | 5.128 | +3.231 | 11.97 | +4.01 | 5.556 | 4.753 |
| no context | 1.908 | +0.011 | 8.14 | +0.18 | 2.119 | 1.723 |
| no history | 1.984 | +0.087 | 8.08 | +0.12 | 2.184 | 1.808 |
| steps=4 | 2.619 | +0.722 | 10.03 | +2.06 | 2.853 | 2.414 |
| segments=1 | 1.898 | +0.000 | 7.98 | +0.01 | 2.105 | 1.715 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.270, 0.176, 0.120, 0.445, 0.282, 0.197, 0.144, 0.290, 0.229, 0.180, 0.134, 0.561, 0.283, 0.146, 0.077, 0.366, 0.180, 0.094, 0.049, 0.140, 0.064, 0.030, 0.014, 0.051, 0.023, 0.011, 0.005, 0.020, 0.009, 0.004, 0.002
- z_H per high-level update: 0.361, 1.166, 0.919, 0.331, 0.133, 0.053, 0.021
- forecast movement between consecutive segments (m): 0.054, 0.024, 0.023

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 4.5% | 44.6% | 48.7% | 2.2% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 3.1% | 8.0% | 25.4% | 43.2% | 15.7% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.324
- HRM low level z_L (team means): 0.353
- HRM encoder x (team means): 0.301
- B3 encoder x (team means): 0.290

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | B3 encoder x | B3 encoder x (mean) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.988 |  |  | 0.992 |  | 0.992 |  | 0.987 |
| team in possession | spread now | 0.841 |  |  | 0.825 |  | 0.880 |  | 0.847 |
| team in possession | displacement 4 s | 0.736 |  |  | 0.746 |  | 0.721 |  | 0.736 |
| team out of possession | velocity now | 0.988 |  |  | 0.994 |  | 0.992 |  | 0.990 |
| team out of possession | spread now | 0.804 |  |  | 0.803 |  | 0.856 |  | 0.816 |
| team out of possession | displacement 4 s | 0.728 |  |  | 0.734 |  | 0.702 |  | 0.732 |
| ball | velocity now | 0.923 |  |  | 0.950 |  | 0.952 |  | 0.941 |
| ball | displacement 4 s | 0.341 |  |  | 0.312 |  | 0.246 |  | 0.338 |
| individual players | speed now |  |  | 0.919 |  | 0.935 |  | 0.915 |  |
| individual players | distance to ball now |  |  | 0.867 |  | 0.825 |  | 0.831 |  |
| individual players | displacement 4 s |  |  | 0.634 |  | 0.582 |  | 0.636 |  |
| window | transition (AUC) |  | 0.844 |  | 0.804 |  | 0.803 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
