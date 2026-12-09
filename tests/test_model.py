"""Unit tests for Hidden Naive Bayes implementation.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Role: Senior ML Engineer & Academic Mentor
"""

import os
import tempfile
import numpy as np
import pytest
from model.hidden_naive_bayes import HiddenNaiveBayes


def test_hnb_cmi_weights_sum_to_one():
    """Mathematical validation: sum_{j != i} W_{ij} must equal 1.0 for each attribute i."""
    rng = np.random.default_rng(42)
    # Synthetic discrete dataset with 4 features and 3 classes
    X = rng.integers(0, 4, size=(100, 4))
    y = rng.integers(0, 3, size=(100,))

    hnb = HiddenNaiveBayes(random_state=42)
    hnb.fit(X, y)

    weights = hnb.weights_
    D = X.shape[1]

    for i in range(D):
        # Attribute cannot be its own parent
        assert weights[i, i] == pytest.approx(0.0)
        # Sum of incoming weights across other attributes must be 1.0
        row_sum = np.sum(weights[i, :])
        assert row_sum == pytest.approx(1.0, rel=1e-5)


def test_hnb_probabilities_sum_to_one():
    """Mathematical validation: predict_proba rows must sum to 1.0 across all classes."""
    rng = np.random.default_rng(42)
    X_train = rng.integers(0, 5, size=(150, 5))
    y_train = rng.integers(0, 4, size=(150,))
    X_test = rng.integers(0, 5, size=(25, 5))

    hnb = HiddenNaiveBayes(random_state=42)
    hnb.fit(X_train, y_train)

    probas = hnb.predict_proba(X_test)

    assert probas.shape == (25, 4)
    # Every row must sum to 1.0
    row_sums = np.sum(probas, axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)
    # Every probability must be in [0, 1]
    assert np.all(probas >= 0.0)
    assert np.all(probas <= 1.0)


def test_hnb_deterministic_reproducibility():
    """Determinism check: same data and seed must produce identical weights and predictions."""
    rng1 = np.random.default_rng(123)
    X = rng1.integers(0, 4, size=(80, 3))
    y = rng1.integers(0, 2, size=(80,))

    hnb1 = HiddenNaiveBayes(random_state=123)
    hnb1.fit(X, y)
    pred1 = hnb1.predict(X)

    hnb2 = HiddenNaiveBayes(random_state=123)
    hnb2.fit(X, y)
    pred2 = hnb2.predict(X)

    np.testing.assert_array_equal(pred1, pred2)
    np.testing.assert_allclose(hnb1.weights_, hnb2.weights_)
    np.testing.assert_allclose(hnb1.cmi_matrix_, hnb2.cmi_matrix_)


def test_hnb_save_load_parity():
    """Serialization check: saved and loaded models must yield identical outputs."""
    rng = np.random.default_rng(42)
    X = rng.integers(0, 3, size=(60, 3))
    y = rng.integers(0, 2, size=(60,))

    hnb = HiddenNaiveBayes(random_state=42)
    hnb.fit(X, y)

    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        hnb.save(tmp_path)
        loaded_hnb = HiddenNaiveBayes.load(tmp_path)

        preds_orig = hnb.predict(X)
        preds_loaded = loaded_hnb.predict(X)
        np.testing.assert_array_equal(preds_orig, preds_loaded)

        probas_orig = hnb.predict_proba(X)
        probas_loaded = loaded_hnb.predict_proba(X)
        np.testing.assert_allclose(probas_orig, probas_loaded)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_hnb_unseen_values_clamping():
    """Edge-case safety: features presenting values beyond trained cardinality must not crash."""
    X_train = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 0, 0],
        [1, 1, 1]
    ])
    y_train = np.array([0, 1, 0, 1])

    hnb = HiddenNaiveBayes()
    hnb.fit(X_train, y_train, cardinalities=[2, 2, 2])

    # Test sample with values 999 and -5 (exceeding domain)
    X_unseen = np.array([[999, -5, 2]])
    pred = hnb.predict(X_unseen)
    proba = hnb.predict_proba(X_unseen)

    assert pred.shape == (1,)
    assert proba.shape == (1, 2)
    assert np.sum(proba) == pytest.approx(1.0)


def test_hnb_explain_interface():
    """Explainability check: explain() must return log-contributions per attribute."""
    X = np.array([
        [0, 1, 2],
        [1, 0, 1],
        [2, 2, 0],
        [1, 1, 1]
    ])
    y = np.array([0, 0, 1, 1])

    hnb = HiddenNaiveBayes()
    hnb.fit(X, y, cardinalities=[3, 3, 3])

    feature_names = ["Nitrogen", "Phosphorus", "Potassium"]
    explanation = hnb.explain(X[0], feature_names=feature_names)

    assert "predicted_class" in explanation
    assert "prior_log_score" in explanation
    assert "feature_log_contributions" in explanation
    assert len(explanation["feature_log_contributions"]) == 3
    for name in feature_names:
        assert name in explanation["feature_log_contributions"]
        assert isinstance(explanation["feature_log_contributions"][name], float)
