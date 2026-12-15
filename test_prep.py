
import pandas as pd
from prep import clean_customers


def test_clean_customers_removes_invalid_and_duplicate_rows():
    raw = pd.DataFrame({
        "customer_id": ["C1", "C2", "C1", "C3"],
        "plan": [" basic ", "PREMIUM", "basic", "standard"],
        "area_type": [" urban ", "RURAL", "urban", "urban"],
        "monthly_fee": ["Rs 1,000", "Rs 2,000", "1000", "500"],
        "churned": [" YES ", "no", "yes", "maybe"],
        "tenure_months": ["12", "6", "12", "0"],
        "avg_speed_mbps": ["50", "", "50", "20"],
        "outages_last_3m": ["2", "1", "2", "0"],
        "support_calls_last_3m": ["3", "2", "3", "1"],
        "late_payments_last_6m": ["1", "0", "1", "0"]
    })

    cleaned = clean_customers(raw)

    assert len(cleaned) == 2
    assert cleaned["customer_id"].tolist() == ["C1", "C2"]
    assert cleaned["plan"].tolist() == ["Basic", "Premium"]
    assert cleaned["churned"].tolist() == [1, 0]
    assert cleaned["monthly_fee"].tolist() == [1000, 2000]


from prep import churn_rate_by


def test_churn_rate_by_calculates_percentage():
    df = pd.DataFrame({
        "plan": ["Basic", "Basic", "Premium", "Premium"],
        "churned": [1, 0, 1, 1]
    })

    result = churn_rate_by(df, "plan")

    assert result["Basic"] == 50.0
    assert result["Premium"] == 100.0


from prep import load_raw


def test_load_raw_preserves_values_as_strings(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "customer_id,monthly_fee\nC1,1000\nC2,\n",
        encoding="utf-8"
    )

    result = load_raw(csv_file)

    assert result["customer_id"].tolist() == ["C1", "C2"]
    assert result["monthly_fee"].tolist() == ["1000", ""]

