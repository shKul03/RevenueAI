"""
Task 1.2 – Historical Pattern Analysis & Defaulter Scoring
Analyses historical data per Account_Name and produces a risk profile
with a numeric score and a human-readable label.
"""

import pandas as pd
import numpy as np


# ── Scoring weights (tune as needed) ──────────────────────────────────────────
WEIGHTS = {
    "writeoff_rate":        40,   # % of invoices that became write-offs
    "partial_rate":         20,   # % of invoices that were only partially paid
    "avg_days_late":        25,   # average days late (normalised 0-1 over 90 days)
    "low_recovery_rate":    15,   # (1 - amount_recovered / amount_invoiced)
}

RISK_LABELS = [
    (75, "High Default Risk"),
    (50, "Chronic Delayer"),
    (25, "Partial Payer"),
    ( 0, "Low Risk"),
]

def derive_status(row):
    paid = row["amount_paid"]
    invoiced = row["invoice_amount"]
    pay_date = row["payment_date"]
    due_date = row["due_date"]
    days_since_due = (pd.Timestamp.today() - due_date).days

    if pd.isna(pay_date) and paid == 0 and days_since_due > 180:
        return "write-off"
    elif paid == 0 or pd.isna(pay_date):
        return "unpaid"
    elif paid < invoiced:
        return "partially_paid"
    elif pay_date <= due_date:
        return "paid_on_time"
    else:
        return "delayed_paid"

def build_payer_profiles(historical: pd.DataFrame) -> pd.DataFrame:
    """
    Groups historical data by account_name and computes per-payer risk metrics.
    Returns one row per payer with score and label.
    Relies on 'derived_status' column added by derive_status().
    """
    # Apply derived status before grouping
    historical = historical.copy()
    historical["derived_status"] = historical.apply(derive_status, axis=1)

    grp = historical.groupby("account_name")

    profiles = pd.DataFrame()
    profiles["total_invoices"]  = grp["invoice_id"].count()
    profiles["total_invoiced"]  = grp["invoice_amount"].sum()
    profiles["total_collected"] = grp["amount_paid"].sum()
    profiles["writeoff_count"]  = grp["derived_status"].apply(
        lambda s: (s == "write-off").sum()
    )
    profiles["partial_count"]   = grp["derived_status"].apply(
        lambda s: (s == "partially_paid").sum()
    )
    profiles["avg_days_late"]   = grp["days_late"].mean().fillna(0).clip(lower=0)

    # Derived rates — rest is unchanged
    profiles["writeoff_rate"]     = profiles["writeoff_count"] / profiles["total_invoices"]
    profiles["partial_rate"]      = profiles["partial_count"]  / profiles["total_invoices"]
    profiles["recovery_rate"]     = (
        profiles["total_collected"] / profiles["total_invoiced"].replace(0, np.nan)
    ).fillna(0)
    profiles["low_recovery_rate"] = 1 - profiles["recovery_rate"]

    profiles["days_late_norm"]    = (profiles["avg_days_late"] / 90).clip(upper=1)

    profiles["risk_score"] = (
        profiles["writeoff_rate"]     * WEIGHTS["writeoff_rate"]    +
        profiles["partial_rate"]      * WEIGHTS["partial_rate"]     +
        profiles["days_late_norm"]    * WEIGHTS["avg_days_late"]    +
        profiles["low_recovery_rate"] * WEIGHTS["low_recovery_rate"]
    ).clip(0, 100).round(1)

    profiles["risk_label"]     = profiles["risk_score"].apply(_label)
    profiles["defaulter_flag"] = profiles["risk_score"] >= 50

    return profiles.reset_index()


def _label(score: float) -> str:
    for threshold, label in RISK_LABELS:
        if score >= threshold:
            return label
    return "Low Risk"


def enrich_current_with_risk(current: pd.DataFrame,
                              profiles: pd.DataFrame) -> pd.DataFrame:
    """
    Left-joins risk profiles onto the current receivables DataFrame.
    Accounts with no history get risk_score=0, risk_label='🟢 Low Risk (No History)'.
    """
    enriched = current.merge(
        profiles[["account_name", "risk_score", "risk_label",
                   "defaulter_flag", "writeoff_rate", "avg_days_late", "recovery_rate"]],
        on="account_name",
        how="left"
    )
    enriched["risk_score"]    = enriched["risk_score"].fillna(0)
    enriched["risk_label"]    = enriched["risk_label"].fillna("Low Risk (No History)")
    enriched["defaulter_flag"]= enriched["defaulter_flag"].fillna(False)
    return enriched


if __name__ == "__main__":
    from data_ingestor import load_data
    current, historical = load_data("POC_Sample_Data.xlsx")

    profiles = build_payer_profiles(historical)
    print("=== PAYER RISK PROFILES ===")
    print(profiles[["account_name", "total_invoices", "writeoff_rate",
                     "avg_days_late", "recovery_rate", "risk_score", "risk_label"
                     ]].sort_values("risk_score", ascending=False).to_string(index=False))

    enriched = enrich_current_with_risk(current, profiles)
    print("\n=== CURRENT WITH RISK ===")
    print(enriched[["invoice_id", "account_name", "outstanding",
                     "aging_days", "risk_score", "risk_label"]].head(15).to_string(index=False))