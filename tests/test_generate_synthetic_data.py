"""Sanity checks for the synthetic dataset generator.

These tests pin the documented contract in docs/DATA_DESIGN.md: score ranges,
the exact target-user scores, category boundaries, reproducibility, and the
generated schema matching the CSV columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic_data import (
    CATEGORY_LABELS,
    DATA_SOURCE,
    build_schema,
    generate,
    performance_category,
)

ROUND_COLUMNS = ["round1", "round2", "round3", "round4", "round5"]
EXPECTED_COLUMNS = [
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


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return generate(n_students=200, round1=72.0, round2=78.0, seed=123)


def test_columns_and_row_count(dataset: pd.DataFrame) -> None:
    assert list(dataset.columns) == EXPECTED_COLUMNS
    assert len(dataset) == 200
    assert dataset["student_id"].is_unique


def test_scores_are_bounded(dataset: pd.DataFrame) -> None:
    for column in ROUND_COLUMNS + ["final_average", "avg_r1_r2", "consistency"]:
        assert dataset[column].between(0, 100).all(), column


def test_target_user_keeps_real_rounds(dataset: pd.DataFrame) -> None:
    target_rows = dataset[dataset["is_target_user"] == 1]
    assert len(target_rows) == 1
    target = target_rows.iloc[0]
    assert target["round1"] == pytest.approx(72.0)
    assert target["round2"] == pytest.approx(78.0)
    assert target["student_id"] == "TARGET_USER"


def test_final_average_is_the_mean_of_rounds(dataset: pd.DataFrame) -> None:
    expected = dataset[ROUND_COLUMNS].mean(axis=1)
    assert np.allclose(dataset["final_average"], expected)


def test_categories_match_final_average(dataset: pd.DataFrame) -> None:
    derived = performance_category(dataset["final_average"])
    assert dataset["performance_category"].astype(str).tolist() == derived.astype(str).tolist()
    assert set(dataset["performance_category"]) <= set(CATEGORY_LABELS)


def test_category_boundaries() -> None:
    scores = pd.Series([59.99, 60.0, 79.99, 80.0])
    labels = performance_category(scores).astype(str).tolist()
    assert labels == ["Low", "Average", "Average", "High"]


def test_no_missing_values(dataset: pd.DataFrame) -> None:
    assert not dataset.isna().any().any()


def test_data_source_label(dataset: pd.DataFrame) -> None:
    assert (dataset["data_source"] == DATA_SOURCE).all()


def test_same_seed_reproduces_the_same_data() -> None:
    first = generate(n_students=100, round1=72.0, round2=78.0, seed=7)
    second = generate(n_students=100, round1=72.0, round2=78.0, seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_changes_the_data() -> None:
    first = generate(n_students=100, round1=72.0, round2=78.0, seed=1)
    second = generate(n_students=100, round1=72.0, round2=78.0, seed=2)
    assert not first.equals(second)


def test_schema_matches_the_dataset(dataset: pd.DataFrame) -> None:
    schema = build_schema(dataset, round1=72.0, round2=78.0, seed=123, n_students=200)
    assert schema["is_synthetic"] is True
    assert schema["row_count"] == len(dataset)
    assert [column["name"] for column in schema["columns"]] == EXPECTED_COLUMNS
    assert schema["generation"]["target_user_round1"] == 72.0
    assert schema["generation"]["target_user_round2"] == 78.0
