import numpy as np
import pandas as pd

from src.data import FEATURES, TARGET, generate_synthetic_dataset
from src.training import build_preprocessor, choose_threshold, metric_dict, predict_customer
from src.copilot import fallback


def test_synthetic_fallback_has_expected_schema():
    df = generate_synthetic_dataset(250)
    assert set(FEATURES + [TARGET]).issubset(df.columns)
    assert set(df[TARGET].unique()).issubset({0, 1})


def test_preprocessor_handles_categorical_and_numeric_features():
    df = generate_synthetic_dataset(80)
    transformed = build_preprocessor().fit_transform(df[FEATURES])
    assert transformed.shape[0] == len(df)
    assert transformed.shape[1] >= len(FEATURES)


def test_threshold_is_valid_probability():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([.05, .2, .4, .45, .7, .9])
    threshold = choose_threshold(y, p)
    assert 0.0 <= threshold <= 1.0


def test_metrics_include_confusion_matrix_counts():
    result = metric_dict(np.array([0, 0, 1, 1]), np.array([.1, .6, .7, .9]), .5)
    assert result["true_positive"] == 2
    assert result["false_positive"] == 1
    assert "pr_auc" in result


def test_retention_fallback_is_cautious():
    customer = {
        "is_active_member": 0, "tenure": 1, "num_of_products": 1
    }
    text = fallback(customer, .72)
    assert "not a certainty" in text
    assert "credit eligibility" in text



def test_groq_connection_reports_missing_key(monkeypatch):
    from src.copilot import test_groq_connection
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    ok, message = test_groq_connection()
    assert ok is False
    assert "not configured" in message
