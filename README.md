# ML Score Prediction Challenge (Round 3)

This project is a personal ML web app (planned) that predicts Round 3/4/5 scores,
estimates a final five-round average, and shows results in a deployed app.

**Current status: Steps 1–3** — a clearly labelled synthetic dataset generator,
a regression baseline with held-out evaluation, and an interactive Streamlit app.

## Project structure

```
ml-score-predictor/
├── app/
│   └── app.py              # interactive score estimate + evaluation dashboard
├── data/
│   ├── raw/                # (optional) any real/historical data you add
│   └── synthetic/          # generated synthetic dataset + schema
├── docs/
│   └── DATA_DESIGN.md      # feature definitions & design rationale
├── models/                 # saved trained models (later)
├── notebooks/              # experiments / Colab-friendly notebooks (later)
├── src/
│   ├── data/
│   │   └── generate_synthetic_data.py
│   └── train_model.py      # synthetic-data regression baseline + evaluation
├── tests/
│   └── test_generate_synthetic_data.py   # sanity checks for the generator
├── pyproject.toml          # package metadata + pytest config
├── requirements.txt
└── README.md
```

## Step 1: Generate the synthetic dataset

The generator creates a clearly labelled synthetic dataset (not real student data).
It simulates plausible score trajectories across 5 rounds for many "students",
including the two known scores for the target user.

```bash
cd /home/stefu/Work/ml-score-predictor
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
# or, with uv: uv venv .venv && uv pip install -r requirements.txt
python src/data/generate_synthetic_data.py \
  --round1 72 --round2 78 \
  --out data/synthetic/scores.csv \
  --schema-out data/synthetic/schema.json
```

Outputs:
- `data/synthetic/scores.csv` — the dataset (rows = simulated students)
- `data/synthetic/schema.json` — machine-readable feature documentation
- The script also prints a small summary so you can sanity-check the data.

## Run the tests

```bash
python -m pytest -q
```

The tests pin the documented contract: score ranges, the target user's real
Round 1/2 scores, category boundaries, reproducibility for a fixed seed, and
the generated schema matching the CSV columns.

## Why synthetic data?
Only two real round scores exist so far, which is not enough to train a reliable ML
model. The synthetic dataset provides volume for practicing the full ML workflow
(regression + classification + evaluation) while being honest about its limits.
See `docs/DATA_DESIGN.md` for the assumptions and the "no data leakage" rules.

## Step 2: Train and evaluate a baseline

Generate the dataset first, then train a plain least-squares regression model:

```bash
python src/train_model.py \
  --data data/synthetic/scores.csv \
  --out models/baseline.json \
  --seed 42
```

The workflow excludes the target-user row from training, reserves a reproducible
holdout split, and compares each future-round model with a training-mean baseline
using MAE and RMSE. The saved JSON includes metrics, coefficients, and estimates
for the target user's Round 3–5 scores and five-round average. Inputs use only
Round 1 and Round 2 signals to avoid future-score leakage.

These metrics measure performance only on held-out **synthetic** rows. The model
is a workflow example, not evidence that its estimates predict real scores.

## Step 3: Run the web app locally

Install dependencies with `pip install -r requirements.txt`, then start Streamlit:

```bash
streamlit run app/app.py
```

The app opens in your browser. Enter your Round 1 and Round 2 scores in the
sidebar to see synthetic Round 3–5 estimates and held-out evaluation metrics.
The app generates its practice cohort in memory and does not overwrite your CSV.

## Deploy on Streamlit Community Cloud

Push this project to a GitHub repository, then create an app at
[share.streamlit.io](https://share.streamlit.io): select the repository, its
branch, and `app/app.py` as the main file. The root `requirements.txt` lists the
runtime dependencies. Community Cloud currently defaults to Python 3.12, which
is suitable for this project. After deployment, the app receives a shareable
`streamlit.app` URL.
