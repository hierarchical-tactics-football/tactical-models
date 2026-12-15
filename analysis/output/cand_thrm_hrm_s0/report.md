# HRM analysis: `runs/colab/cand_thrm_hrm_s0`

Data: `/Users/rayyanaamir/Desktop/GitHub/hierarchical-tactics-football/data-pipeline/exploratory-data-analysis/dfl_metrica`. Split `val` (2022 windows); probes fitted on 4000 `train` windows. Control: `runs/b3_s0_long`. Seed noise: ~0.02 m players, ~0.1 m ball.

## Verdicts

- **the high level (another window's z_H):** removing it changes player ADE@4s by +1.596 m and ball by +3.945 m -> used.
- **message passing in the core:** removing it changes player ADE@4s by +0.717 m and ball by +1.590 m -> used.
- **iteration:** z_L changes 13.0% per step in the last steps (first: 26.9%); z_H 38.5% per update in the last updates.
- **slowness:** between windows 1 s apart z_H moves 0.40 of a random pair's distance, team-pooled z_L 0.48 -> z_H is slower.
- **specialisation:** the high-level state beats every pooled agent representation by more than 0.02 on 1 of 9 team, ball and phase probes (window: transition (AUC)). Largest margin: +0.033 (window: transition (AUC)).
- **low-level attention:** self 4%, teammates 50%, opponents 43%, ball 3%; agents within 10 m get 0.9x the attention a uniform spread would give.

## 1. Knockouts (ADE@4s, metres; change from the full model)

`high=shuffle` gives each window another window's real z_H: the fair test of whether window-specific high-level information is used. `high=zero`, `no pool` and fewer `steps` also feed the network inputs it never saw in training, so part of their effect is breakage, not lost information.

| knockout | players | Δ | ball | Δ | players, transition | players, settled |
|---|---:|---:|---:|---:|---:|---:|
| full model | 2.006 | +0.000 | 8.25 | +0.00 | 2.222 | 1.816 |
| high=shuffle | 3.601 | +1.596 | 12.19 | +3.95 | 4.379 | 2.919 |
| high=zero | 4.833 | +2.827 | 11.39 | +3.14 | 5.009 | 4.678 |
| no interaction | 2.723 | +0.717 | 9.84 | +1.59 | 2.942 | 2.531 |
| no edge_bias | 2.008 | +0.003 | 8.25 | +0.01 | 2.225 | 1.818 |
| no pool | 5.296 | +3.290 | 10.90 | +2.65 | 5.455 | 5.156 |
| no context | 2.016 | +0.010 | 8.38 | +0.14 | 2.237 | 1.821 |

## 2. Iteration dynamics

Relative change ||z_new - z_old|| / ||z_new|| per update, averaged over windows (tracked agents).

- z_L per low-level step: 0.269, 0.129, 0.096, 0.088, 0.945, 0.670, 0.373, 0.165, 0.101, 0.446, 0.311, 0.196, 0.169, 0.167, 0.354, 0.253, 0.236, 0.224, 0.221, 0.539, 0.523, 0.489, 0.463, 0.402, 0.439, 0.280, 0.188, 0.133, 0.100, 0.239, 0.158, 0.110, 0.080, 0.060, 0.203, 0.144, 0.101, 0.072
- z_H per high-level update: 1.192, 0.597, 0.526, 0.607, 0.428, 0.342
- forecast movement between consecutive segments (m): 

## 3. Low-level attention (last step, players as queries)

| self | teammates | opponents | ball |
|---:|---:|---:|---:|
| 4.4% | 49.6% | 43.1% | 2.9% |

| distance to the other agent | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40–200 m |
|---|---:|---:|---:|---:|---:|
| attention | 2.8% | 8.2% | 26.1% | 42.9% | 15.6% |
| uniform spread | 3.7% | 9.1% | 27.2% | 42.4% | 13.1% |

## 4. Slowness (between windows 1 s apart, relative to random pairs; lower = slower)

1698 pairs of consecutive windows (same sequence and possession).

- HRM high level z_H (team slots): 0.400
- HRM low level z_L (team means): 0.482
- HRM encoder x (team means): 0.264
- B3 encoder x (team means): 0.290

## 5. Probes (R² on val; transition: AUC)

| what | target | HRM high level z_H | HRM high level z_H (3 slots) | B3 encoder x | B3 encoder x (mean) | HRM encoder x | HRM encoder x (mean) | HRM low level z_L | HRM low level z_L (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| team in possession | velocity now | 0.974 |  |  | 0.992 |  | 0.985 |  | 0.979 |
| team in possession | spread now | 0.728 |  |  | 0.825 |  | 0.919 |  | 0.808 |
| team in possession | displacement 4 s | 0.718 |  |  | 0.746 |  | 0.654 |  | 0.715 |
| team out of possession | velocity now | 0.977 |  |  | 0.994 |  | 0.985 |  | 0.982 |
| team out of possession | spread now | 0.773 |  |  | 0.803 |  | 0.871 |  | 0.799 |
| team out of possession | displacement 4 s | 0.700 |  |  | 0.734 |  | 0.647 |  | 0.704 |
| ball | velocity now | 0.886 |  |  | 0.950 |  | 0.809 |  | 0.908 |
| ball | displacement 4 s | 0.292 |  |  | 0.312 |  | 0.262 |  | 0.261 |
| individual players | speed now |  |  | 0.919 |  | 0.872 |  | 0.848 |  |
| individual players | distance to ball now |  |  | 0.867 |  | 0.853 |  | 0.773 |  |
| individual players | displacement 4 s |  |  | 0.634 |  | 0.529 |  | 0.560 |  |
| window | transition (AUC) |  | 0.837 |  | 0.804 |  | 0.799 |  |  |

Probes show what is linearly decodable, not what the model uses; knockouts show use.
