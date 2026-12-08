# tactical-models

The model sandbox for *Thinking Fast and Slow on the Pitch* (CSC413): forecasting the next 4 s of 22 players and the ball from 4 s of tracking data, and testing whether a Hierarchical Reasoning Model (HRM) core does this better than simpler cores.

![HRM and LSTM forecasts on one validation window](viz/output/hrm_vs_lstm_val1820.gif)

*One validation window (a transition), animated at real time. First 4 s observed, then the true next 4 s (filled dots and solid paths) against each model's forecast: □ dashed = HRM, △ dotted = LSTM. Blue = team in possession, orange = out of possession, black = ball. Errors in the legend are for this window, in metres. The HRM shown is the `refine` variant (25 epochs) and the LSTM a 16-epoch run, both from a single machine; full results are in [findings.md](findings.md).*

## What's here
| folder | contents |
|---|---|
| [htf/](htf/) | shared graph encoder, the cores (B3, LSTM, HRM), decoder, metrics, `train.py` |
| [candidate_architectures/](candidate_architectures/) | hand-picked alternative models, one training script, Colab runner |
| [nas/](nas/) | architecture search over shared settings and HRM module sizes |
| [viz/](viz/) | forecast visualizer (`python3 -m viz.run`) |

- **Start with [plan.md](plan.md)** (status) and [findings.md](findings.md) (results, dated).
- [CLAUDE.md](CLAUDE.md) has the interface contract and invariants.
- The data and loader live in the sibling repo `data-pipeline`, cloned next to this one.

**Result so far:** all cores tie on players (about 1.85 m ADE@4s). HRM + slot history is the one consistent gain, on the ball (7.63 vs 7.90 m, 3 seeds).
