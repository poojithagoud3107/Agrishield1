"""Unit tests for data preprocessing and feature transformations.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Role: Senior ML Engineer & Academic Mentor
"""

import os
import numpy as np
import pandas as pd
import pytest
from model.preprocessing import (
    CategoricalEncoder,
    EqualFrequencyDiscretizer,
    TabularPreprocessor,
)
from scripts.verify_datasets import normalize_crop_columns, normalize_fertilizer_columns


def test_discretizer_fit_only_on_train():
    """Confirms bin edges are calculated strictly on training data."""
    train_df = pd.DataFrame({"feat1": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]})
    test_df = pd.DataFrame({"feat1": [5, 25, 95, 200]})  # Includes out-of-range values

    discretizer = EqualFrequencyDiscretizer(n_bins=4)
    discretizer.fit(train_df, ["feat1"])

    transformed_train = discretizer.transform(train_df, ["feat1"])
    transformed_test = discretizer.transform(test_df, ["feat1"])

    # Bins should strictly be within [0, n_bins-1]
    assert transformed_train["feat1"].min() >= 0
    assert transformed_train["feat1"].max() <= 3

    # Test values 5 (below min) and 200 (above max) safely clamped to 0 and 3
    assert transformed_test["feat1"].iloc[0] == 0
    assert transformed_test["feat1"].iloc[-1] == 3


def test_categorical_encoder_unseen_category():
    """Confirms novel/unseen categorical values map safely to the reserved unseen index."""
    train_df = pd.DataFrame({"soil": ["Clayey", "Sandy", "Loamy"]})
    test_df = pd.DataFrame({"soil": ["Sandy", "UnknownVolcanicSoil", "Clayey"]})

    encoder = CategoricalEncoder()
    encoder.fit(train_df, ["soil"])

    assert encoder.num_categories_["soil"] == 4  # 3 known + 1 unseen

    transformed = encoder.transform(test_df, ["soil"])
    unseen_code = encoder.unseen_codes_["soil"]

    # UnknownVolcanicSoil should map to the unseen index
    assert transformed["soil"].iloc[1] == unseen_code
    # Known categories must NOT map to unseen index
    assert transformed["soil"].iloc[0] != unseen_code
    assert transformed["soil"].iloc[2] != unseen_code


def test_tabular_preprocessor_pipeline():
    """Tests the combined pipeline transforming mixed numeric and nominal features."""
    df = pd.DataFrame({
        "n": [10.0, 50.0, 90.0, 120.0],
        "p": [20.0, 40.0, 60.0, 80.0],
        "soil_type": ["Loamy", "Clayey", "Sandy", "Black"],
        "target": ["crop_a", "crop_b", "crop_a", "crop_b"]
    })

    prep = TabularPreprocessor(
        numeric_features=["n", "p"],
        categorical_features=["soil_type"],
        n_bins=2
    )
    prep.fit(df, df["target"])

    matrix = prep.transform(df)
    assert matrix.shape == (4, 3)
    assert prep.get_feature_cardinalities() == [2, 2, 5]

    # Test single transform dictionary
    sample = {"n": 55.0, "p": 35.0, "soil_type": "Clayey"}
    sample_matrix = prep.transform_single(sample)
    assert sample_matrix.shape == (1, 3)


def test_actual_datasets_no_nulls():
    """Validates that real benchmark datasets exist and contain zero missing values."""
    crop_path = os.path.join("dataset", "crop_recommendation.csv")
    fert_path = os.path.join("dataset", "fertilizer_recommendation.csv")

    assert os.path.exists(crop_path), f"Missing dataset: {crop_path}"
    assert os.path.exists(fert_path), f"Missing dataset: {fert_path}"

    df_crop = normalize_crop_columns(pd.read_csv(crop_path))
    df_fert = normalize_fertilizer_columns(pd.read_csv(fert_path))

    assert df_crop.isna().sum().sum() == 0, "Crop dataset has missing values!"
    assert df_fert.isna().sum().sum() == 0, "Fertilizer dataset has missing values!"
    assert len(df_crop) == 2200
    assert len(df_fert) == 99
