
# AI-assisted (ChatGPT), checked by me

import json
import sys
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import load_raw, clean_customers


NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"



# AI-assisted (ChatGPT), checked by me
def split_data(df, features=FEATURES):
    X_train, X_test, y_train, y_test = train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42
    )

    return X_train, X_test, y_train, y_test



# AI-assisted (ChatGPT), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric),
        ("text", categorical_pipeline, categorical)
    ])

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe


# AI-assisted (ChatGPT), checked by me
def evaluate(pipe, X_test, y_test):

    pred = pipe.predict(X_test)

    results = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(
            precision_score(y_test, pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }

    return results


# AI-assisted (ChatGPT), checked by me
def group_report(y_true, y_pred, groups):

    report_data = pd.DataFrame({
        "group": groups,
        "actual": list(y_true),
        "predicted": list(y_pred)
    })

    rows = []

    for group, data in report_data.groupby("group", sort=True):

        customers = len(data)
        actual_churn_pct = round(data["actual"].mean() * 100, 1)
        predicted_churn_pct = round(data["predicted"].mean() * 100, 1)

        actual_churners = data["actual"].sum()

        if actual_churners == 0:
            recall = 0.0
        else:
            recall = round(
                ((data["actual"] == 1) & (data["predicted"] == 1)).sum()
                / actual_churners,
                3
            )

        rows.append({
            "group": group,
            "customers": customers,
            "actual_churn_pct": actual_churn_pct,
            "predicted_churn_pct": predicted_churn_pct,
            "recall": recall
        })

    return pd.DataFrame(rows).set_index("group")

# AI-assisted (ChatGPT), checked by me
def main():

    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    all_results = {}
    trained_pipelines = {}

    for name, model in models.items():

        pipe = build_pipeline(model)

        pipe.fit(X_train, y_train)

        results = evaluate(pipe, X_test, y_test)

        all_results[name] = results
        trained_pipelines[name] = pipe

        print(name, results)


            # AI-assisted (ChatGPT), checked by me
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    balanced_pipe = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    cv_scores = cross_val_score(
        balanced_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        "Logistic Balanced CV F1:",
        round(cv_scores.mean(), 3),
        "+/-",
        round(cv_scores.std(), 3)
    )
        # AI-assisted (ChatGPT), checked by me
    leak_features = FEATURES + ["final_bill_raised"]
    leak_categorical = CATEGORICAL + ["final_bill_raised"]

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = split_data(
        df,
        features=leak_features
    )

    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=leak_categorical
    )

    leak_pipe.fit(X_train_leak, y_train_leak)

    leak_results = evaluate(
        leak_pipe,
        X_test_leak,
        y_test_leak
    )

    all_results["leakage"] = leak_results

    print("leakage", leak_results)

        # AI-assisted (ChatGPT), checked by me
    balanced_model = trained_pipelines["logistic_balanced"]

    balanced_predictions = balanced_model.predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    fairness_report = group_report(
        y_test,
        balanced_predictions,
        groups
    )

    print("\nFairness Report:")
    print(fairness_report)

        # AI-assisted (ChatGPT), checked by me
    output_folder = Path("out")
    output_folder.mkdir(exist_ok=True)

    with open(output_folder / "metrics.json", "w") as file:
        json.dump(all_results, file, indent=4)

    print("\nMetrics saved successfully!")

# AI-assisted (ChatGPT), checked by me
if __name__ == "__main__":
    main()    







