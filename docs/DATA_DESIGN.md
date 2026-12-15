# Data design (Step 1)

## Context and honesty
The challenge requires predicting Round 3/4/5 scores from only two known real
scores (Round 1 and Round 2). Two data points cannot train a reliable model, so
this project uses a **clearly labelled synthetic dataset** to practice the full
ML workflow. Synthetic data encodes assumptions; it does **not** guarantee
real-world accuracy. Any real/historical data added later should be kept separate
and cited.

## Goal of the synthetic data
Simulate plausible 5-round score trajectories for many students so that:
- Regression models can learn to predict future round scores / final average.
- Classification models can learn to predict a performance category.
- The target user (you) is represented as one row with your real Round 1/2 scores.

## Features (columns)

| Column | Type | Range / values | Description |
|---|---|---:|---|
| `student_id` | string | `S0001`… | Synthetic student identifier. |
| `is_target_user` | int | 0/1 | 1 for the row that represents the real user (real Round 1/2 scores). |
| `round1` | float | 0–100 | Round 1 score. |
| `round2` | float | 0–100 | Round 2 score. |
| `round3` | float | 0–100 | Round 3 score (synthetic "ground truth" for training). |
| `round4` | float | 0–100 | Round 4 score (synthetic). |
| `round5` | float | 0–100 | Round 5 score (synthetic). |
| `final_average` | float | 0–100 | Mean of round1..round5. |
| `performance_category` | category | High/Average/Low | High >= 80, Average 60–<80, Low < 60 (based on final_average). |
| `trend_r2_minus_r1` | float | -100–100 | `round2 - round1`; simple momentum signal. |
| `avg_r1_r2` | float | 0–100 | Mean of the two known rounds; baseline ability signal. |
| `consistency` | float | 0–100 | 100 - (std dev of round1..round5 scaled); higher = steadier performance. |
| `improvement_slope` | float | approx -20–20 | Least-squares slope of score vs. round (1..5); overall trajectory. |
| `data_source` | string | `synthetic_v1` | Provenance label so synthetic rows are never confused with real data. |

## How the data is generated (plain language)
1. **Latent ability**: each synthetic student gets a hidden "ability" level around
   the middle of the score range, with natural variation.
2. **Personal trend**: each student gets a small upward/flat/downward tendency so
   some improve over rounds and some dip.
3. **Round noise**: each round adds a bit of random variation (a good/bad day).
4. **Mean reversion**: extreme scores drift slightly toward the student's ability,
   which keeps trajectories realistic.
5. **Clamping**: scores are clipped to 0–100.
6. **Target row**: one row is overwritten to carry the user's real Round 1 and
   Round 2 scores; its future rounds are generated from the same assumptions but
   are *not* claimed as the real outcome.

A fixed random seed makes the dataset reproducible.

## No data leakage (rules for later modelling)
When you build models (Step 2+), respect these rules:
- **Features (inputs)** must use only information available at prediction time.
  For predicting Round 3/4/5 from the start, use `round1`, `round2`,
  `avg_r1_r2`, `trend_r2_minus_r1` (and similar early signals). Do NOT use
  `round3/4/5`, `final_average`, `consistency`, `improvement_slope`, or
  `performance_category` as inputs to predict those same targets.
- **Targets** (what you predict): e.g. `round3` / `round4` / `round5` /
  `final_average` for regression; `performance_category` for classification.
- **Split** train/test before fitting. Fit any scalers/encoders on the training
  set only.
- Keep the `is_target_user` row out of training if you use it as "your" case;
  never evaluate on the same row you tuned against.

## Known limitations
- Synthetic patterns are only as good as the assumptions above.
- Real performance depends on factors not modelled (exam difficulty, preparation,
  health, etc.).
- With only two real scores, the app should present predictions as estimates, not
  guarantees.
