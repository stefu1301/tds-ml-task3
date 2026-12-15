#!/usr/bin/env python3
"""Train and evaluate a small synthetic-data baseline for future score rounds.

The model is a plain least-squares regression. Its estimates demonstrate a
workflow; they are not validated predictions of real student performance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["round1", "round2", "avg_r1_r2", "trend_r2_minus_r1"]
TARGETS = ["round3", "round4", "round5"]


def design_matrix(frame: pd.DataFrame) -> np.ndarray:
    values = frame[FEATURES].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(values)), values])


def fit_coefficients(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit ordinary least squares with an intercept column in x."""
    return np.linalg.lstsq(x, y, rcond=None)[0]


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
    }


def train_and_evaluate(frame: pd.DataFrame, seed: int, test_fraction: float) -> dict:
    required = set(FEATURES + TARGETS + ["is_target_user", "data_source"])
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if not (frame["data_source"] == "synthetic_v1").all():
        raise ValueError("This baseline accepts only rows labelled synthetic_v1.")

    pool = frame.loc[frame["is_target_user"] == 0].reset_index(drop=True)
    if len(pool) < 10:
        raise ValueError("At least 10 non-target synthetic rows are required.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    test_size = max(1, int(round(len(pool) * test_fraction)))
    test_idx, train_idx = order[:test_size], order[test_size:]
    if not len(train_idx):
        raise ValueError("The split leaves no rows for training.")

    x = design_matrix(pool)
    models = {}
    metrics = {}
    for target in TARGETS:
        y = pool[target].to_numpy(dtype=float)
        coefficients = fit_coefficients(x[train_idx], y[train_idx])
        prediction = x[test_idx] @ coefficients
        baseline = np.full(len(test_idx), y[train_idx].mean())
        metrics[target] = {
            "model": regression_metrics(y[test_idx], prediction),
            "train_mean_baseline": regression_metrics(y[test_idx], baseline),
        }
        # Refit on all non-target rows for the saved model and target estimate.
        full_coefficients = fit_coefficients(x, y)
        models[target] = [float(value) for value in full_coefficients]

    target_rows = frame.loc[frame["is_target_user"] == 1]
    if len(target_rows) != 1:
        raise ValueError("Dataset must contain exactly one target-user row.")
    target_x = design_matrix(target_rows)
    estimates = {
        target: float(np.clip(target_x @ np.asarray(models[target]), 0, 100)[0])
        for target in TARGETS
    }
    known = target_rows.iloc[0]
    estimates["estimated_final_average"] = float(
        np.mean([known["round1"], known["round2"], *estimates.values()])
    )

    return {
        "model_name": "ordinary_least_squares",
        "data_source": "synthetic_v1",
        "is_synthetic": True,
        "warning": (
            "Practice baseline trained on synthetic data. Metrics describe a held-out "
            "synthetic split and do not establish real-world accuracy."
        ),
        "features": FEATURES,
        "targets": TARGETS,
        "seed": seed,
        "split": {
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "target_user_excluded_from_training": True,
        },
        "metrics": metrics,
        "coefficients": {
            target: {"intercept": values[0], **dict(zip(FEATURES, values[1:]))}
            for target, values in models.items()
        },
        "target_user_estimates": estimates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/synthetic/scores.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "models/baseline.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not 0.05 <= args.test_fraction <= 0.5:
        parser.error("--test-fraction must be between 0.05 and 0.5")

    result = train_and_evaluate(pd.read_csv(args.data), args.seed, args.test_fraction)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved synthetic baseline -> {args.out}")
    print("Held-out metrics (MAE / RMSE):")
    for target, scores in result["metrics"].items():
        model = scores["model"]
        baseline = scores["train_mean_baseline"]
        print(
            f"  {target}: model {model['mae']:.2f} / {model['rmse']:.2f}; "
            f"mean baseline {baseline['mae']:.2f} / {baseline['rmse']:.2f}"
        )
    print("Target-user estimates (synthetic):")
    for name, value in result["target_user_estimates"].items():
        print(f"  {name}: {value:.1f}")
    print("These estimates are for workflow practice, not real-world guidance.")


if __name__ == "__main__":
    main()
