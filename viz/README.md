# Forecast visualizer

Shows one 8 s window as the game-state graph (22 players + ball): 4 s observed, then 4 s of the true future against each model's forecast.

```bash
python3 -m viz.run --run runs/cand_kin_b3_s0 --pick transition          # GIF in viz/output/
python3 -m viz.run --run runs/b3_s0_long --run runs/cand_kin_b3_s0 --index 1820 --format png
python3 -m viz.run --run runs/cand_kin_b3_s0 --pick worst --what ball --zoom --b2
python3 -m viz.run --help
```

- **Models:** any run folder with a `best.pt`, from `htf/train.py` or `candidate_architectures/train.py`. Repeat `--run` to compare; `--label` renames them. `--b2` adds constant velocity.
- **Windows:** `--index N` in the split (default `val`), or `--pick transition | settled | random` (with `--seed`), or `--pick worst | best | median` by the first model's player or ball error (`--what`). `test` and `metrica` need `--allow-test`; they are kept for final numbers.
- **Output:** `.gif` (default; 40 frames at real time, `--fps` to change), `.mp4` (needs ffmpeg), or `.png`, one still with every path. Files go to `viz/output/` (gitignored). The script also prints each model's ADE@4s for that window.
- **Reading it:** colour = team in possession (blue), out of possession (orange), ball (black). Filled dots are observed, then true positions; hollow markers are forecasts, one shape per model, with dashed predicted paths. Grey edges join agents closer than `--radius` m (15 by default; `--no-edges` hides them). The models' encoders use a fully connected graph; the radius only keeps the picture readable. The team in possession always attacks to the right.
- **Data version:** checkpoints don't record it. Every run made on this Mac before 2026-12-07 used data v1 (the default). For data-v2 runs (e.g. from Colab), set `HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2`, or the model gets inputs it wasn't trained on.

In Python: `ForecastViz(item, {"name": forecast}).save("x.gif")` or `.summary("x.png")`; `viz.models.load_run(folder)` and `forecast(model, item)` give the forecasts.
