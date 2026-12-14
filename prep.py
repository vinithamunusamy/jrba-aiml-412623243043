# AI-assisted (ChatGPT), checked by me

import pandas as pd
import sys
from pathlib import Path
import matplotlib.pyplot as plt


def load_raw(path):
    raw = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )
    return raw


# AI-assisted (ChatGPT), checked by me

def clean_customers(raw):
    df = raw.copy()

    # R1: Remove extra spaces
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Convert plan and area_type to title case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Clean monthly fee
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(
        df["monthly_fee"], errors="coerce"
    ).astype(int)

    # R4: Convert churned Yes/No to 1/0
    df["churned"] = df["churned"].str.lower()
    df = df[df["churned"].isin(["yes", "no"])].copy()
    df["churned"] = df["churned"].map({"yes": 1, "no": 0})

    # R5: Remove duplicate customer IDs
    df = df.drop_duplicates(
        subset="customer_id", keep="first"
    )

    # R6: Keep valid tenure values
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[df["tenure_months"] >= 1].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert average speed to numeric
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert count columns to integers
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for col in count_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0).astype(int)

    return df[raw.columns].reset_index(drop=True)


# AI-assisted (ChatGPT), checked by me

def churn_rate_by(df, column):
    result = (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )

    return result



# AI-assisted (ChatGPT), checked by me
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    # Get input CSV path
    if len(argv) > 0:
        file_path = argv[0]
    else:
        file_path = "data/customers.csv"

    # Load and clean data
    raw = load_raw(file_path)
    df = clean_customers(raw)

    # Create output folder
    output_dir = Path("out")
    output_dir.mkdir(exist_ok=True)

    # Save cleaned data
    df.to_csv(output_dir / "customers_clean.csv", index=False)

    # Print required results
    churn_rate = df["churned"].mean() * 100
    missing_speed = df["avg_speed_mbps"].isna().sum()

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(df)}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    # Calculate churn rates
    payment_churn = churn_rate_by(df, "payment_mode")
    support_churn = churn_rate_by(df, "support_calls_last_3m")

    # Create two bar charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(payment_churn.index.astype(str), payment_churn.values)
    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")

    axes[1].bar(support_churn.index.astype(str), support_churn.values)
    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_xlabel("Support Calls")
    axes[1].set_ylabel("Churn Rate (%)")

    plt.tight_layout()
    plt.savefig(output_dir / "eda.png")
    plt.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())


