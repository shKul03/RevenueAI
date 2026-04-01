"""
Task 1.1 – Data Ingestion & Standardization
Loads Current (Apex Care Multispeciality) and Historical sheets,
standardizes to a common internal schema, and returns clean DataFrames.
"""

import pandas as pd
from datetime import date

# ── Internal schema column names ──────────────────────────────────────────────
STANDARD_CURRENT_COLS = {
    "Payer_Category": "payer_category",
    "Account_Name":   "account_name",
    "Patient_Name":   "patient_name",
    "Invoice_Number": "invoice_id",
    "Hospital_Location": "location",
    "Invoice_Date":   "invoice_date",
    "Due_Date":       "due_date",
    "Invoice_Amount": "invoice_amount",
    "Amount_Paid":    "amount_paid",
    "Payment_Status": "payment_status",
    "Payment_Date":   "payment_date",
}

STANDARD_HISTORICAL_COLS = {
    **STANDARD_CURRENT_COLS,
    "Final_Status": "final_status",
}

# ── Loader ─────────────────────────────────────────────────────────────────────
def load_data(filepath: str,
              current_sheet: str = "Apex Care Multispeciality",
              historical_sheet: str = "Historical data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (current_df, historical_df) standardized to internal schema.
    Easy to swap sheet names or column mappings per hospital without changing
    downstream logic.
    """
    raw_current    = pd.read_excel(filepath, sheet_name=current_sheet)
    raw_historical = pd.read_excel(filepath, sheet_name=historical_sheet)

    current    = _standardize(raw_current,    STANDARD_CURRENT_COLS,    is_historical=False)
    historical = _standardize(raw_historical, STANDARD_HISTORICAL_COLS, is_historical=True)

    return current, historical


def _standardize(df: pd.DataFrame, col_map: dict, is_historical: bool) -> pd.DataFrame:
    df = df.rename(columns=col_map).copy()

    # Ensure date columns are proper datetime
    for col in ["invoice_date", "due_date", "payment_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Numeric coercion
    for col in ["invoice_amount", "amount_paid"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Derived: outstanding balance
    df["outstanding"] = df["invoice_amount"] - df["amount_paid"]

    # Derived: aging from today (for current) or from payment_date (for historical)
    today = pd.Timestamp(date.today())
    if not is_historical:
        df["aging_days"] = (today - df["due_date"]).dt.days.clip(lower=0)
    else:
        # Historical: how many days late was the actual payment?
        df["days_late"] = (df["payment_date"] - df["due_date"]).dt.days

    # Payer category normalisation – uppercase, strip whitespace
    df["payer_category"] = df["payer_category"].str.strip().str.upper()

    return df


if __name__ == "__main__":
    current, historical = load_data("POC_Sample_Data.xlsx")
    print("=== CURRENT DATA ===")
    print(current[["invoice_id", "account_name", "payer_category",
                    "invoice_amount", "outstanding", "aging_days"]].head(10).to_string())
    print("\n=== HISTORICAL DATA ===")
    print(historical[["invoice_id", "account_name", "final_status",
                       "invoice_amount", "amount_paid", "days_late"]].head(10).to_string())