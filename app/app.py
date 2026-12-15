"""Streamlit interface for the synthetic score prediction workflow."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from data.generate_synthetic_data import generate  # noqa: E402
from train_model import train_and_evaluate  # noqa: E402


st.set_page_config(page_title="Score Predictor", page_icon="📊", layout="wide")
st.title("Round Score Predictor")
st.caption("A practice app using a clearly labelled synthetic dataset.")

st.warning(
    "These are estimates from simulated data, not reliable forecasts of your real "
    "scores. Only your Round 1 and Round 2 inputs are treated as real."
)

with st.sidebar:
    st.header("Your known scores")
    round1 = st.number_input("Round 1", min_value=0.0, max_value=100.0, value=72.0, step=1.0)
    round2 = st.number_input("Round 2", min_value=0.0, max_value=100.0, value=78.0, step=1.0)
    st.caption("The synthetic cohort is regenerated with a fixed seed for consistency.")

dataset = generate(n_students=500, round1=round1, round2=round2, seed=42)
result = train_and_evaluate(dataset, seed=42, test_fraction=0.2)
estimates = result["target_user_estimates"]

st.subheader("Synthetic baseline estimates")
cols = st.columns(4)
for col, label, key in zip(
    cols,
    ["Round 3", "Round 4", "Round 5", "Estimated five-round average"],
    ["round3", "round4", "round5", "estimated_final_average"],
):
    col.metric(label, f"{estimates[key]:.1f} / 100")

st.subheader("Held-out synthetic evaluation")
st.write(
    "Mean absolute error (MAE) and root mean squared error (RMSE) compare the "
    "regression model with a simple training-mean baseline. Lower is better."
)
rows = []
for target, scores in result["metrics"].items():
    rows.append(
        {
            "Predicted round": target.replace("round", "Round "),
            "Model MAE": scores["model"]["mae"],
            "Mean baseline MAE": scores["train_mean_baseline"]["mae"],
            "Model RMSE": scores["model"]["rmse"],
            "Mean baseline RMSE": scores["train_mean_baseline"]["rmse"],
        }
    )
st.dataframe(pd.DataFrame(rows).set_index("Predicted round").round(2), use_container_width=True)

with st.expander("How this works and its limits"):
    st.markdown(
        """
        - The app simulates 500 score histories and excludes your target row from training.
        - It trains a least-squares regression model using only Round 1 and Round 2 signals.
        - Evaluation uses a reproducible 20% holdout of the other synthetic rows.
        - The displayed errors describe this synthetic simulation only. Real outcomes may differ substantially.
        """
    )
