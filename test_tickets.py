import pandas as pd

from tickets import (
    clean_text,
    build_text_model,
    train_and_evaluate,
    predict_ticket,
    top_words,
)


def test_clean_text():
    assert clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"


def test_train_and_evaluate():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = train_and_evaluate(df)

    assert len(X_test) == 60
    assert metrics["accuracy"] == 0.967
    assert metrics["macro_f1"] == 0.963


def test_predict_ticket():
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = predict_ticket(
        model, "Net not working since morning"
    )

    assert category == "no_connection"
    assert 0 <= probability <= 1


def test_unclear_ticket():
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = predict_ticket(model, "hello")

    assert category == "needs_human"

def test_top_words():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = train_and_evaluate(df)

    assert top_words(model, "no_connection", 3) == [
        "internet", "no", "no internet"
    ]