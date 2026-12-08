# HRM analysis: `runs/hrmhist_s0_full`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/exploratory-data-analysis/dfl_metrica`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `runs/b3_s0_long`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +0.128 m and ball by +1.018 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.363 m and ball by +1.813 m -> used.
- **refinement segments 2+:** removing it changes player ADE@4s by +0.002 m and ball by +0.029 m -> not measurably used (within seed noise).
- **refinement:** segments 2+ move the forecast by 0.244, 0.080, 0.028 m and change its error by -0.002 m (players) / -0.029 m (ball) -> they don't improve it: refinement does no useful work.
- **iteration:** z_L changes 0.2% per step in the last steps (first: 22.6%); z_H 0.6% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.51 of a random pair's distance, team-pooled z_L 0.43 -> no slower than z_L.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 1 of 9 team, ball and phase probes (window: transition (AUC)). Largest margin: +0.030 (window: transition (AUC)).
- **low-level attention:** self 8%, teammates 42%, opponents 44%, ball 6%; agents within 10 m get 1.3x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 1.873 | +0.000 | 7.58 | +0.00 | 2.092 | 1.680 |
| high=shuffle | 2.001 | +0.128 | 8.60 | +1.02 | 2.255 | 1.778 |
| high=zero | 2.742 | +0.869 | 8.77 | +1.20 | 2.902 | 2.601 |
| no interaction | 2.235 | +0.363 | 9.39 | +1.81 | 2.493 | 2.009 |
| no edge_bias | 1.880 | +0.008 | 7.58 | +0.01 | 2.094 | 1.693 |
| no pool | 1.995 | +0.122 | 8.18 | +0.60 | 2.216 | 1.800 |
| no context | 1.887 | +0.014 | 7.72 | +0.15 | 2.105 | 1.695 |
| no history | 1.899 | +0.026 | 7.78 | +0.20 | 2.095 | 1.726 |
| steps=4 | 1.870 | -0.002 | 7.56 | -0.02 | 2.091 | 1.677 |
| segments=1 | 1.874 | +0.002 | 7.61 | +0.03 | 2.098 | 1.678 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.226, 0.134, 0.086, 0.313, 0.176, 0.116, 0.080, 0.074, 0.048, 0.033, 0.023, 0.029, 0.020, 0.015, 0.011, 0.013, 0.009, 0.007, 0.005, 0.007, 0.005, 0.004, 0.003, 0.004, 0.003, 0.002, 0.002, 0.002, 0.002, 0.001, 0.001
- z_H per high-level update: 0.196, 0.060, 0.026, 0.015, 0.009, 0.006, 0.005
- forecast movement between consecutive segments (m): 0.244, 0.080, 0.028

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 8.5% | 41.7% | 44.1% | 5.7% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 5.1% | 11.0% | 28.7% | 36.4% | 10.4% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.509
- HRM low level z_L (team means): 0.433
- HRM encoder x (team means): 0.310
- B3 encoder x (team means): 0.290

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | B3 encoder x | B3 encoder x (mean) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.975 |  |  | 0.992 |  | 0.992 |  | 0.985 |
| team in possession | spread now | 0.682 |  |  | 0.825 |  | 0.784 |  | 0.764 |
| team in possession | displacement 4 s | 0.727 |  |  | 0.746 |  | 0.724 |  | 0.735 |
| team out of possession | velocity now | 0.975 |  |  | 0.994 |  | 0.994 |  | 0.986 |
| team out of possession | spread now | 0.666 |  |  | 0.803 |  | 0.843 |  | 0.761 |
| team out of possession | displacement 4 s | 0.714 |  |  | 0.734 |  | 0.709 |  | 0.730 |
| ball | velocity now | 0.891 |  |  | 0.950 |  | 0.954 |  | 0.902 |
| ball | displacement 4 s | 0.348 |  |  | 0.312 |  | 0.244 |  | 0.331 |
| individual players | speed now |  |  | 0.919 |  | 0.945 |  | 0.912 |  |
| individual players | distance to ball now |  |  | 0.867 |  | 0.808 |  | 0.796 |  |
| individual players | displacement 4 s |  |  | 0.634 |  | 0.582 |  | 0.632 |  |
| window | transition (AUC) |  | 0.834 |  | 0.804 |  | 0.793 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
