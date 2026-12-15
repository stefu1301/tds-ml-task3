#!/usr/bin/env python3
"""Generate a clearly labelled SYNTHETIC dataset for the ML Score Prediction Challenge.

This script exists for Step 1 of the project: create transparent, documented data
that can be used later to practice regression/classification. It does NOT train
models and it does NOT claim real-world accuracy.

Usage:
    python src/data/generate_synthetic_data.py --round1 72 --round2 78
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_SOURCE = "synthetic_v1"
CATEGORY_LABELS = ["Low", "Average", "High"]
ROOT = Path(__file__).resolve().parents[2]


def clamp(values: np.ndarray, lo: float = 0.0, hi: float = 100.0) -> np.ndarray:
    return np.clip(values, lo, hi)


def performance_category(avg: pd.Series) -> pd.Series:
    """Low < 60 <= Average < 80 <= High (matches docs/DATA_DESIGN.md)."""
    return pd.cut(
        avg,
        bins=[-np.inf, 60.0, 80.0, np.inf],
        labels=CATEGORY_LABELS,
        right=False,
    )


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    rounds = df[["round1", "round2", "round3", "round4", "round5"]]
    df = df.copy()
    df["final_average"] = rounds.mean(axis=1)
    df["performance_category"] = performance_category(df["final_average"])
    df["trend_r2_minus_r1"] = df["round2"] - df["round1"]
    df["avg_r1_r2"] = (df["round1"] + df["round2"]) / 2.0
    # Consistency: 100 minus a scaled std dev (std of 0 => 100, std of 20 => 0).
    std = rounds.std(axis=1, ddof=0)
    df["consistency"] = clamp(100 - (std / 20.0) * 100)
    # Overall trajectory: least-squares slope of score against round number (1..5).
    x = np.arange(1, 6, dtype=float)
    x_centered = x - x.mean()
    denom = (x_centered ** 2).sum()
    y = rounds.to_numpy(dtype=float)
    y_centered = y - y.mean(axis=1, keepdims=True)
    df["improvement_slope"] = (y_centered * x_centered).sum(axis=1) / denom
    df["data_source"] = DATA_SOURCE
    return df


def generate(
    n_students: int,
    round1: float,
    round2: float,
    seed: int,
    noise_std: float = 6.0,
    trend_std: float = 2.0,
) -> pd.DataFrame:
    """Generate n_students synthetic rows including one target-user row.

    Model (plain language):
      - each student has a latent ability and a small personal trend per round
      - each round = ability + trend * (round_index - 1) + noise
      - scores are gently pulled toward ability (mean reversion) and clamped to 0-100
    """
    rng = np.random.default_rng(seed)

    # Latent ability centered near the user's known average, with realistic spread.
    user_avg = (round1 + round2) / 2.0
    ability = rng.normal(loc=user_avg, scale=10.0, size=n_students)
    ability = clamp(ability, 25, 98)

    # Per-student trend (points per round). Small so most trajectories are plausible.
    trend = rng.normal(loc=0.0, scale=trend_std, size=n_students)
    trend = np.clip(trend, -5.0, 5.0)

    rounds = []
    for i in range(5):  # round indices 0..4 correspond to Round 1..5
        noise = rng.normal(loc=0.0, scale=noise_std, size=n_students)
        raw = ability + trend * i + noise
        # Mean reversion: pull extreme values slightly toward ability.
        score = 0.85 * raw + 0.15 * ability
        rounds.append(clamp(score))

    df = pd.DataFrame(
        {
            "student_id": [f"S{i+1:04d}" for i in range(n_students)],
            "is_target_user": 0,
            "round1": rounds[0],
            "round2": rounds[1],
            "round3": rounds[2],
            "round4": rounds[3],
            "round5": rounds[4],
        }
    )

    # Make the first row the target user with the REAL known scores.
    df.loc[0, "student_id"] = "TARGET_USER"
    df.loc[0, "is_target_user"] = 1
    df.loc[0, "round1"] = float(round1)
    df.loc[0, "round2"] = float(round2)
    # Re-generate the target user's future rounds conditioned on their known start.
    # We keep this synthetic and explicit: these are simulated, not real outcomes.
    target_ability = clamp(np.array([user_avg]), 0, 100)[0]
    target_trend = float(np.clip((round2 - round1) * 0.3, -5.0, 5.0))
    for i, col in enumerate(["round3", "round4", "round5"], start=2):
        noise = float(rng.normal(0.0, noise_std))
        raw = target_ability + target_trend * i + noise
        df.loc[0, col] = float(clamp(np.array([0.85 * raw + 0.15 * target_ability]))[0])

    df = compute_features(df)

    # Nice column order.
    ordered = [
        "student_id",
        "is_target_user",
        "round1",
        "round2",
        "round3",
        "round4",
        "round5",
        "final_average",
        "performance_category",
        "trend_r2_minus_r1",
        "avg_r1_r2",
        "consistency",
        "improvement_slope",
        "data_source",
    ]
    return df[ordered]


def build_schema(df: pd.DataFrame, round1: float, round2: float, seed: int, n_students: int) -> dict:
    return {
        "dataset_name": "synthetic_ml_score_prediction",
        "data_source": DATA_SOURCE,
        "is_synthetic": True,
        "warning": (
            "Synthetic data for practice only. It encodes assumptions and does NOT "
            "guarantee real-world accuracy. Do not confuse with real scores."
        ),
        "generation": {
            "n_students": n_students,
            "seed": seed,
            "target_user_round1": round1,
            "target_user_round2": round2,
            "method": "latent ability + per-student trend + gaussian noise + mean reversion + clamp to [0,100]",
        },
        "leakage_rules": {
            "safe_inputs_for_predicting_future_rounds": [
                "round1",
                "round2",
                "avg_r1_r2",
                "trend_r2_minus_r1",
            ],
            "do_not_use_as_inputs_when_they_are_targets": [
                "round3",
                "round4",
                "round5",
                "final_average",
                "performance_category",
                "consistency",
                "improvement_slope",
            ],
        },
        "columns": [
            {"name": "student_id", "type": "string", "description": "Synthetic student identifier."},
            {"name": "is_target_user", "type": "int", "values": [0, 1], "description": "1 for the row representing the real user (real Round 1/2 scores)."},
            {"name": "round1", "type": "float", "range": [0, 100], "description": "Round 1 score."},
            {"name": "round2", "type": "float", "range": [0, 100], "description": "Round 2 score."},
            {"name": "round3", "type": "float", "range": [0, 100], "description": "Round 3 score (synthetic)."},
            {"name": "round4", "type": "float", "range": [0, 100], "description": "Round 4 score (synthetic)."},
            {"name": "round5", "type": "float", "range": [0, 100], "description": "Round 5 score (synthetic)."},
            {"name": "final_average", "type": "float", "range": [0, 100], "description": "Mean of round1..round5."},
            {"name": "performance_category", "type": "category", "values": CATEGORY_LABELS, "description": "High>=80, Average 60-<80, Low<60 (from final_average)."},
            {"name": "trend_r2_minus_r1", "type": "float", "description": "round2 - round1 (momentum)."},
            {"name": "avg_r1_r2", "type": "float", "range": [0, 100], "description": "Mean of round1 and round2."},
            {"name": "consistency", "type": "float", "range": [0, 100], "description": "Higher = steadier scores across rounds."},
            {"name": "improvement_slope", "type": "float", "description": "Least-squares slope of score vs round number."},
            {"name": "data_source", "type": "string", "description": "Provenance label; always synthetic_v1 for this file."},
        ],
        "row_count": len(df),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a synthetic score dataset (Step 1).")
    p.add_argument("--round1", type=float, required=True, help="Your real Round 1 score (0-100).")
    p.add_argument("--round2", type=float, required=True, help="Your real Round 2 score (0-100).")
    p.add_argument("--n-students", type=int, default=500, help="Number of synthetic rows to generate (default: 500).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic" / "scores.csv", help="Output CSV path.")
    p.add_argument("--schema-out", type=Path, default=ROOT / "data" / "synthetic" / "schema.json", help="Output schema JSON path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    for name, value in [("round1", args.round1), ("round2", args.round2)]:
        if not (0 <= value <= 100):
            raise SystemExit(f"{name} must be between 0 and 100 (got {value}).")
    if args.n_students < 50:
        raise SystemExit("--n-students should be at least 50 to be useful.")

    df = generate(
        n_students=args.n_students,
        round1=args.round1,
        round2=args.round2,
        seed=args.seed,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.schema_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    schema = build_schema(df, args.round1, args.round2, args.seed, args.n_students)
    args.schema_out.write_text(json.dumps(schema, indent=2))

    target = df[df["is_target_user"] == 1].iloc[0]
    print(f"Wrote {len(df)} rows -> {args.out}")
    print(f"Wrote schema       -> {args.schema_out}")
    print("\nTarget user (real R1/R2, synthetic R3-R5):")
    print(target[["round1", "round2", "round3", "round4", "round5", "final_average", "performance_category"]].to_string())
    print("\nClass balance (synthetic):")
    print(df["performance_category"].value_counts().to_string())
    print("\nNOTE: This dataset is SYNTHETIC (labelled). It does not guarantee real-world accuracy.")


if __name__ == "__main__":
    main()
