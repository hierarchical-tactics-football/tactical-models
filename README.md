# Thinking Fast and Slow on the Pitch

**A graph neural network with a Hierarchical Reasoning Model (HRM) core that forecasts the next 4 s of play (22 players and the ball) from 4 s of soccer tracking data.** CSC413 course project, University of Toronto.

![Temporal HRM, temporal LSTM and constant-velocity forecasts on a settled test window](docs/figures/test_settled.gif)

*A test window in settled play, animated at real time: 4 s observed, then the true next 4 s (filled dots, solid paths) against each model's forecast (hollow markers, dashed paths). Blue: team in possession, attacking right. Orange: opponents. Black: ball. The window is a better-than-typical case, picked by a fixed rule: the 25th percentile of the temporal HRM's ball error among settled test windows in which the ball travels at least 15 m. The HRM follows the pass (ADE: ball 3.5 m, players 1.4 m); the LSTM (ball 9.0 m) and constant velocity (9.1 m) miss it. A typical failure is [example (b) below](#examples-on-the-test-set).*

## Introduction

Analysts use tracking data to ask which passes are about to open, which defender will press, and how fast a team reorganizes after losing the ball. Each question needs a forecast of where everyone will be a few seconds from now. Two processes drive that future: fast reactions between nearby players (fractions of a second) and slower team behaviour such as building an attack or pressing (several seconds).

We build a deep model whose structure mirrors this:
- a **graph neural network** (GNN) encodes each frame as a graph of the 23 agents;
- an **HRM core** ([Wang et al., 2025](https://arxiv.org/abs/2506.21734)) steps through time with a *fast* low-level module, updating every agent every 0.2 s, and a *slow* high-level module, updating one state per team every 1 s;
- the model then predicts the next 4 s one step at a time.

We ask whether the hierarchy helps, by comparing the model with an LSTM in the same pipeline, an HRM whose two levels run at the same rate, and HRM's original design. The short answer: the HRM core forecasts the **ball** better than the LSTM, while the LSTM is slightly better on **players**, and the separation of timescales speeds up training but is not what makes the ball forecast better ([Results](#results)).

## Model

### Architecture

![Forward pass of the temporal HRM](docs/figures/architecture.png)

The final model, the **temporal HRM** (`thrm2` in the code), computes a forecast as follows. Shapes are for a batch of B windows with N = 23 agents and d = 128.

1. **Encode each observed frame** (t = 1…20, 0.2 s apart). Each agent is a node with 9 features (position, velocity, position relative to the ball, minutes played, distance covered, high-speed running) plus learned embeddings of its type (in possession, out of possession, ball) and role (goalkeeper, defender, midfielder, forward). Edges join every pair of agents and carry their displacement, distance and whether they are teammates. An MLP maps the nodes to d = 128, then two graph-attention layers pass messages between agents, giving **h_t** (B, 23, 128).
2. **Low level, every frame.** z_L (B, 23, 128) holds one state per agent: `z_L ← f_L(z_L + B(z_H) + h_t)`. `f_L` is a Transformer block whose attention runs over the agents, with a learned bias from the edge features and a learned penalty on distance, so each head can choose how local to be. `B(z_H)` adds each agent's team state (the ball gets the third state).
3. **High level, every 5th frame (1 s).** z_H (B, 3, 128) holds one state per team and one for the ball and match context: `z_H ← f_H(z_H + P(z_L) + c)`. `P` pools each team's agents by attention, and `c` embeds the match minute, goal difference, time since possession changed, and the last on-ball event.
4. **Forecast, 20 steps.** At each step, an MLP maps `z_L + B(z_H)` to a correction that is added to a damped-velocity step, `v·τ·(1 − e^(−s/τ))` with a decay time τ learned per agent type. The predicted positions are added to the last position, turned into a new frame (edges recomputed), and fed back through steps 1–3, so the model rolls forward to 4 s.

`f_L` and `f_H` follow HRM: post-norm Transformer blocks (4 heads, RMSNorm, SwiGLU feed-forward, no biases). There are no player-identity embeddings, so the model is equivariant to the order of the agents. Code: [candidate_architectures/temporal.py](candidate_architectures/temporal.py) (`TemporalHRM`), using the modules in [htf/models/](htf/models/).

### Parameters: 670,235

| part | parameters | where they come from |
|---|---:|---|
| Node input MLP + type and role embeddings | 19,904 | (9 + 2×8) → 128 → 128 |
| 2 graph-attention layers | 183,042 | per layer: sender, receiver and edge projections to width 64, attention score, message map, feed-forward 128 → 256 → 128, two LayerNorms |
| Low-level block `f_L` | 197,888 | QKV 128 × 384 (49,152), output 16,384, SwiGLU 3 × 128 × 344 (132,096), two RMSNorm gains (256) |
| High-level block `f_H` | 197,888 | same as `f_L` |
| Pooling `P` | 33,152 | 3 learned queries (384), key and value maps (2 × 16,384) |
| Context embedding `c` | 21,056 | event-type and event-team embeddings (192), MLP (3 + 32) → 128 → 128 (20,864) |
| Initial states, edge bias, distance penalty | 532 | z_L0 (128), z_H0 (3 × 128), 4 × 4 edge-bias weights, 4 distance weights |
| Output head | 16,770 | MLP 128 → 128 → 2 |
| Damped-velocity decay times | 3 | one τ per agent type |

`python3 -m candidate_architectures.train --list` prints the count for every model.

### Comparison models
All learned models share the graph encoder design, the data and the training procedure.

| model | code | parameters | what it isolates |
|---|---|---:|---|
| Constant velocity / damped velocity | `htf/baselines.py` | 0 / 3 | physical extrapolation |
| Graph-only (B3) | `b3` | 340k | the encoder alone: a GRU over the encoded frames, then an MLP |
| **Temporal LSTM** (main baseline) | `tlstm2` | 483k | the same pipeline with a 2-layer per-agent LSTM in place of the HRM core |
| Single-rate HRM | `thrm2_flat` | 670k | identical to the temporal HRM, but the high level updates every frame |
| Static HRM | `hrm_hist` | 860k | HRM's original form: refines one summary of the past (2 cycles × 4 steps, 4 supervised segments) |

### Examples on the test set

![A successful and an unsuccessful test-set forecast](docs/figures/test_examples.png)

The two windows are picked by a fixed rule: the 5th and 95th percentile of ball error among test windows in which the ball ends at least 15 m from where it started. Faint lines are observed, solid lines true, and dashed lines predicted.
- **(a) Successful:** settled play. The model follows the ball down the left wing and most of its turn infield (ball error 2.0 m averaged over 4 s), and the players' movements (1.1 m).
- **(b) Unsuccessful:** a transition. Play was moving back towards the left; around the change of possession, both teams turn and the ball goes back to the right. The model continues the backward movement, so almost every player and the ball are wrong in the same direction (players 5.2 m, ball 16.2 m). This is the typical failure: the model extrapolates the flow of play and misses sudden reversals.

## Data

### Sources
| source | matches | tracking | used for |
|---|---:|---|---|
| [DFL / IDSSE](https://doi.org/10.1038/s41597-025-04505-y) (Bassek et al., 2025), CC-BY 4.0 | 7 (German Bundesliga 1 and 2, 2022/23) | in-stadium cameras, 25 Hz, 99.7% of player positions tracked | train (5), validation (1), test (1) |
| [SkillCorner open data](https://github.com/SkillCorner/opendata), MIT | 20 (Australian A-League, 2024/25) | broadcast video, 10 Hz; a median of 64% of player positions measured, the rest extrapolated and flagged | train (18); 2 held out, unused |

Both are loaded with [kloppy](https://github.com/PySport/kloppy). We started with the five DFL training matches; our larger models overfitted them, so we added SkillCorner. **The data is not in this repository.** The preprocessing code and loader live in the team's [data-pipeline](https://github.com/hierarchical-tactics-football/data-pipeline) repository (`exploratory-data-analysis/dfl_metrica/preprocess.py --version 2`, `soccer_dataset.py`), which downloads the raw data from its providers.

### Summary statistics
A **window** is 8 s: 4 s observed and 4 s forecast, at 5 Hz, with a new window every 1 s.

| split | matches | windows | transitions |
|---|---:|---:|---:|
| train | 5 DFL + 18 SkillCorner | 49,410 (12,427 + 36,983) | 30% (36% DFL, 29% SkillCorner) |
| validation | 1 DFL | 2,022 | 47% |
| test | 1 DFL | 2,783 | 28% |

![Speeds and constant-velocity error of the two training sources](docs/figures/eda.png)

- **Speeds:** players move at a median of 2.3 m/s (95th percentile 5.3), the ball at 5.9 m/s (95th percentile 18.3; DFL). The two sources have similar distributions. Because the ball is much faster and turns abruptly, we report players and ball separately.
- **Difficulty:** a constant-velocity forecast's player error roughly triples from 2 s to 4 s (2.6 → 7.3 m on DFL training matches), and its ball error reaches 28 m at 4 s on validation.
- **Transitions**, the period around a change of possession, are harder for every model, and their share varies by match (28–47% in DFL).

### Transformations
1. Positions in metres from the pitch centre; each window is rotated by 180° when needed so the team in possession attacks to the right.
2. Out-of-play frames dropped; resampled to 5 Hz. Velocities use past positions only. Our first data version used central differences, which leaked 40 ms of the future into the last observed velocity, so we fixed it.
3. Windows kept only if the ball is tracked in all 40 steps. Missing players are masked in attention and in the loss, and extrapolated SkillCorner positions may be inputs but are never targets.
4. Context per window: match minute, goal difference, time since possession changed, type and team of the last on-ball event. Distance covered and high-speed running can't be measured from broadcast video, so they are set to the training mean for SkillCorner.
5. Positions scaled by (52.5, 34) m and velocities by 10 m/s; other features standardized with training statistics.
6. **Augmentation:** during training, each window is reflected across the pitch's long axis (y → −y) with probability 0.5.

### Splits
Neighbouring windows overlap by up to 7 s, so a random split would put near-copies of test windows in training. We therefore **split by match**: whole matches go to train, validation or test. Validation and test are DFL matches, where almost every position is measured. Model and epoch selection use validation only. The final model was chosen on validation; all models with three seeds were then compared on the test match.

## Training

The loss is the mean Euclidean distance in metres between predicted and true positions, over all agents and steps with a measured target. AdamW (learning rate 3·10⁻⁴, weight decay 0.01), batch size 64, gradient norm clipped at 1, at most 60 epochs, stopping after 8 epochs without improvement, keeping the epoch with the lowest validation player error. For the temporal HRM, an epoch takes about 6 min on a Colab T4 GPU and under 2 min on a U of T lab RTX 4080, where some of the seeds were trained.

![Training curves of the final model, three seeds](docs/figures/training_curve.png)

The training loss (all agents, including the ball) keeps falling, while validation error flattens after about 15 epochs; the best epochs are 19–29, and early stopping ends training 8 epochs later. With only the 5 DFL matches, the same model overfitted much earlier.

### Hyperparameter tuning
All tuning used the validation match.
- **Shared settings.** An evolutionary architecture search ([nas/](nas/)) on the five DFL matches tried 88 configurations of the encoder, decoder, module sizes and training settings for the graph-only, LSTM and static HRM cores. We retrained the winners with three new seeds each (27 runs): no setting beat the defaults by more than seed noise (at most 0.016 m on players and 0.05 m on the ball), so we kept them (d = 128, 4 heads, 2 graph layers, learning rate 3·10⁻⁴). The search's own scores were optimistic: its best HRM scored 7.45 m on the ball on its search seed but 7.64 m on fresh seeds. It also showed the main pattern early: all 9 HRM runs beat all 9 LSTM runs on the ball (−0.24 m against the tuned LSTM), while players tied. The temporal models came later and were not searched.
- **Structure mattered more than size.** We tried a series of designs ([candidate_architectures/](candidate_architectures/)) and diagnosed the HRM after each ([analysis/](analysis/)). The first HRM refined a static summary of the past, and its "slow" state turned out to change faster than its fast one. Stepping the core through time fixed that design problem. The damped-velocity starting point and the distance penalty in attention then reduced error from 2.01 to 1.95 m (players) and 8.25 to 7.96 m (ball) on the five-match data. Adding the SkillCorner matches (and fixing the velocity leak) brought it to 1.82 / 7.30 m.
- **What didn't help:** a larger space-time Transformer encoder (it overfitted), more refinement segments, and 10 s instead of 4 s of history.

## Results

### Metrics
**ADE** (average displacement error) is the mean distance between predicted and true positions over the 4 s forecast; **FDE** (final displacement error) is the distance at 4 s. Both are in metres, are standard for trajectory forecasting, and separate overall from long-horizon accuracy. We report players and the ball separately (their errors differ about fourfold), and transitions separately from settled play.

### Quantitative results

Validation, mean ± std over 3 seeds (ADE@4s; FDE@4s is the 3-seed mean):

| model | player ADE | player FDE | ball ADE | ball FDE |
|---|---:|---:|---:|---:|
| Constant velocity | 2.97 | 6.95 | 13.46 | 28.24 |
| Damped velocity | 2.75 | 6.07 | 9.70 | 18.59 |
| Graph-only (1 seed) | 1.86 | – | 7.73 | – |
| Temporal LSTM | **1.81 ± 0.03** | 4.28 | 7.64 ± 0.10 | 14.96 |
| Static HRM | 1.83 ± 0.01 | 4.28 | 7.45 ± 0.06 | 14.70 |
| Single-rate HRM | 1.83 ± 0.01 | 4.28 | **7.23 ± 0.05** | 14.32 |
| **Temporal HRM** (final) | 1.82 ± 0.01 | 4.26 | 7.30 ± 0.06 | 14.31 |

**Test** (3 seeds per model, evaluated after the final model was chosen on validation):

| model | player ADE | player FDE | ball ADE | ball FDE | player / ball ADE, transitions | player / ball ADE, settled |
|---|---:|---:|---:|---:|---:|---:|
| Constant velocity | 2.86 | 6.69 | 12.96 | 27.10 | 3.44 / 15.24 | 2.63 / 12.06 |
| Damped velocity | 2.63 | 5.82 | 9.50 | 18.23 | 3.07 / 10.33 | 2.46 / 9.16 |
| Temporal LSTM | **1.68 ± 0.03** | 3.94 | 6.86 ± 0.05 | 13.51 | 2.00 / 8.10 | 1.56 / 6.37 |
| Static HRM | 1.70 ± 0.00 | 3.97 | 6.74 ± 0.09 | 13.45 | 1.99 / 7.93 | 1.59 / 6.28 |
| Single-rate HRM | 1.69 ± 0.01 | 3.92 | **6.46 ± 0.02** | 12.88 | 1.98 / 7.70 | 1.58 / 5.97 |
| **Temporal HRM** (final) | 1.70 ± 0.01 | 3.96 | 6.56 ± 0.02 | 12.97 | 1.99 / 7.78 | 1.59 / 6.08 |

![Validation error by forecast time, and ball error relative to the LSTM](docs/figures/results.png)

- **Ball: the HRM core is better.** All six temporal and single-rate HRM runs (7.19–7.33 m) beat all three LSTM runs (7.55–7.75 m). Averaged over seeds, the temporal HRM is 0.34 m better (95% bootstrap interval over the validation match's 80 sequences of play: 0.18 to 0.54 m), from about 1 s into the forecast onwards and in both transitions and settled play.
- **Players: the LSTM is slightly better**, by about 0.02 m (1%), mostly at short range (0.23 against 0.25 m at 1 s). It also needs about twice as many epochs (43–53 against 19–29).
- **The hierarchy is not why.** With its high level updating every frame, the HRM reaches the same error (1.83 / 7.23 against 1.82 / 7.30 m), only more slowly. On the test match it is slightly more accurate (1.69 / 6.46 against 1.70 / 6.56 m). Its "slow" state changes as much between windows 1 s apart as the fast states do, and holds little team-level information beyond an average of the players. It works as a shared summary that every agent reads, not as a slow planner. HRM's refinement segments do no useful work either: one segment matches four.
- **Data mattered as much as architecture.** On the five DFL matches, the temporal HRM overfitted and lost to the graph-only model; with the SkillCorner matches it became one of the best.

The examples above show the qualitative picture. Forecasts follow the flow of play and most passes, but are cautious when play branches: on the test match, the median distance between the ball's start and end points over 4 s is 14.6 m in the forecasts against 18.4 m in reality.

### Is this reasonable?
Yes, given the problem. Over 4 s the error is 1.7 m for players on a 105 m pitch (test), 35% below the best physical extrapolation, and the ball error is 31% lower. The remaining error is largely irreducible with one prediction per window: a player about to pass left or right has two plausible futures, and a loss on distance rewards the point between them. That is why the ball forecasts are cautious and why the failures cluster at transitions. Very different models (LSTM, three HRM variants) end within 0.04 m of each other on players, which also suggests a shared limit, either from the data's uncertainty or from the shared encoder. Predicting several futures with probabilities is the natural next step.

## Ethical considerations
- **Consent and privacy.** Professional players are tracked under league agreements, not individual research consent, and the DFL data name them. We discard names, use positional roles instead of identities, and never report physical-load features for individual players.
- **Misuse.** A club could rate a player's "decision quality" by comparing their movement with our forecast. That would be wrong: the model learns what is typical in 23 matches, so inventive players would look mistaken, and using such scores for selection or contracts would present a small sample's habits as objective. Forecasts could also inform in-play betting, so we work only with historical matches.
- **Limitations of the data.** All matches are men's professional football in two countries; errors may be larger for women's, youth or amateur football. The SkillCorner positions come from broadcast video and are partly extrapolated. Collecting tracking data at lower levels could mean surveilling people, including minors, who never agreed to it.
- **Limitations of the model.** It gives one future per window and is cautious exactly when play branches (interceptions, shots, a team turning back). The final model was selected on a single validation match, and the comparison with the LSTM is confounded by match context, which only the HRM receives.

## Authors
| member | contributions |
|---|---|
| Rayyan Aamir | Data pipeline integration and expansion (Metrica and SkillCorner loaders, the velocity fix, 10 s history); graph encoder, graph-only and LSTM baselines; candidate architectures, including the temporal HRM and its controls; HRM analysis; forecast visualizer; Colab training tools; report |
| Inayah Dhaliwal | HRM core training and refinement options (one-step gradient, test-time segments), the HRM history input, three-seed baseline study; Colab training runs |
| Yash (Sahib) Sethi | Original DFL data extraction code ([data-pipeline](https://github.com/hierarchical-tactics-football/data-pipeline)); architecture search on a U of T lab GPU ([nas/](nas/)): three search stages (88 configurations) and a 27-run fresh-seed confirmation; 5 of the final seeds on the lab GPU (`thrm2` s2, `hrm_hist` s1–2, `tlstm2` s1–2) |
| Jaejo Antony Manjila | Colab training runs (`thrm2` s0, initial `hrm_hist` s1-2) |

The whole team trained the final seeds on Colab and Lab GPU and wrote the report.

## Using the code

```bash
pip install -r requirements.txt
# The data comes from the data-pipeline repository, cloned next to this one.
export HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2

python3 -m candidate_architectures.train --list                  # models and parameter counts
python3 -m candidate_architectures.train --model thrm2 --seed 0  # train the final model (resumes if rerun)
python3 scripts/evaluate.py runs/cand_thrm2_hrm_s0               # validation ADE/FDE
python3 scripts/evaluate.py --split test --allow-test runs/cand_thrm2_hrm_s0   # held-out test
python3 -m viz.run --run runs/cand_thrm2_hrm_s0 --pick transition              # animate a forecast
python3 scripts/make_figures.py                                  # the figures in this README
python3 tests/test_models.py && python3 tests/test_candidate_architectures.py
```

[candidate_architectures/colab.ipynb](candidate_architectures/colab.ipynb) runs the same training on a Colab GPU, with one cell per model and resuming after disconnects. Model weights are not included.

| folder | contents |
|---|---|
| [htf/](htf/) | data access, graph encoder, cores (graph-only, LSTM, static HRM), decoder, metrics |
| [candidate_architectures/](candidate_architectures/) | the temporal HRM and its controls, other designs we tried, the training script |
| [analysis/](analysis/) | tests of what the HRM's levels do (interventions, probes, slowness, attention) |
| [nas/](nas/) | architecture search |
| [viz/](viz/) | forecast visualizer |
| [scripts/](scripts/) | evaluation, figures, sanity checks |
| [findings.md](findings.md) | dated log of every run and what we learned from it |
