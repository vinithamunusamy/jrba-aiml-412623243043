
import pytest
import ml_utils


def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES"]) == [1, 0, 1]


def test_encode_labels_invalid_answer():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["Maybe"])


def test_scaler_fits_only_training_data():
    import numpy as np
    from sklearn.model_selection import train_test_split

    X = np.array([[1], [2], [3], [4], [1000], [6], [7], [8]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    _, _, _, _, scaler = ml_utils.split_and_scale(
        X, y, test_size=0.25, seed=42
    )

    assert np.isclose(scaler.mean_[0], X_train.mean())
    
def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]

def test_confusion_counts():
    y_true = [1, 1, 1, 0, 0]
    y_pred = [0, 0, 1, 1, 0]

    assert ml_utils.confusion_counts(y_true, y_pred) == (1, 1, 2, 1)

def test_precision_recall_zero_division():
    precision, recall = ml_utils.precision_recall(
        [0, 0, 0],
        [0, 0, 0]
    )

    assert precision == 0.0
    assert recall == 0.0

def test_f1_uses_harmonic_mean():
    assert ml_utils.f1(0.8, 0.4) == 0.533

