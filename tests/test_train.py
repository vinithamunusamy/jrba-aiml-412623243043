import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from train import split_data, build_pipeline, evaluate, group_report


@pytest.fixture
def sample_df():
    rows = []

    for i in range(40):
        rows.append({
            "tenure_months": 1 + i,
            "monthly_fee": 300 + i * 5,
            "avg_speed_mbps": 10 + i,
            "outages_last_3m": i % 4,
            "support_calls_last_3m": i % 3,
            "late_payments_last_6m": i % 2,
            "plan": ["basic", "premium"][i % 2],
            "payment_mode": ["UPI", "Card"][i % 2],
            "churned": i % 2,
        })

    return pd.DataFrame(rows)


def test_split_data_keeps_train_and_test_separate(sample_df):
    X_train, X_test, y_train, y_test = split_data(sample_df)

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert y_train.value_counts().to_dict() == {0: 15, 1: 15}
    assert y_test.value_counts().to_dict() == {0: 5, 1: 5}


def test_build_pipeline_fits_and_predicts(sample_df):
    X_train, X_test, y_train, y_test = split_data(sample_df)

    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)

    predictions = pipe.predict(X_test)

    assert len(predictions) == len(y_test)
    assert set(predictions).issubset({0, 1})


def test_evaluate_returns_expected_metrics(sample_df):
    X_train, X_test, y_train, y_test = split_data(sample_df)

    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)

    results = evaluate(pipe, X_test, y_test)

    assert set(results.keys()) == {
        "accuracy", "precision", "recall", "f1", "confusion"
    }

    for metric in ["accuracy", "precision", "recall", "f1"]:
        assert 0 <= results[metric] <= 1

    assert len(results["confusion"]) == 2
    assert all(len(row) == 2 for row in results["confusion"])


def test_group_report_calculates_group_metrics_and_zero_recall():
    report = group_report(
        pd.Series([1, 0, 1, 0, 0]),
        pd.Series([1, 1, 0, 0, 0]),
        pd.Series(["Urban", "Urban", "Urban", "Rural", "Rural"])
    )

    assert list(report.index) == ["Rural", "Urban"]
    assert report.loc["Rural", "customers"] == 2
    assert report.loc["Rural", "actual_churn_pct"] == 0.0
    assert report.loc["Rural", "recall"] == 0.0
    assert report.loc["Urban", "actual_churn_pct"] == 66.7
    assert report.loc["Urban", "predicted_churn_pct"] == 66.7
    assert report.loc["Urban", "recall"] == 0.5