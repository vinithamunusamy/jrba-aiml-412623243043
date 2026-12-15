import pytest
import ml_utils


def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES"]) == [1, 0, 1]


def test_encode_labels_invalid_answer():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["Maybe"])