"""
Task 1.2 – Historical Pattern Analysis & Defaulter Scoring
Analyses historical data per Account_Name and produces a risk profile
with a numeric score and a human-readable label.

Change log:
  - avg_days_late now treats write-offs as 90 days late (previously NaN → 0,
    which zeroed out the 25-point days_late component for pure write-off payers)
  - __main__ block updated to use data_ingestor (SQLite-backed)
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
    (75, "🔴 High Default Risk"),
    (50, "🟠 Chronic Delayer"),
    (25, "🟡 Partial Payer"),
    ( 0, "🟢 Low Risk"),
]


def build_payer_profiles(historical: pd.DataFrame) -> pd.DataFrame:
    """
    Groups historical data by account_name and computes per-payer risk metrics.
    Returns one row per payer with score and label.
    """
    historical = historical.copy()

    grp = historical.groupby("account_name")

    profiles = pd.DataFrame()
    profiles["total_invoices"]  = grp["invoice_id"].count()
    profiles["total_invoiced"]  = grp["invoice_amount"].sum()
    profiles["total_collected"] = grp["amount_paid"].sum()
    profiles["writeoff_count"]  = grp["final_status"].apply(
        lambda s: (s.str.strip().str.lower() == "write-off").sum()
    )
    profiles["partial_count"]   = grp["payment_status"].apply(
        lambda s: (s.str.strip().str.lower() == "partially paid").sum()
    )

    # Write-offs have no payment_date so days_late = NaN.
    # Treat them as 90 days late (max penalty) so they contribute to the score
    # instead of silently zeroing out the 25-point avg_days_late component.
    def _effective_days_late(group):
        wo_mask       = group["final_status"].str.strip().str.lower() == "write-off"
        days          = group["days_late"].copy()
        days[wo_mask] = 90
        return days.mean()

    profiles["avg_days_late"] = grp.apply(_effective_days_late).clip(lower=0)

    # Derived rates
    profiles["writeoff_rate"]     = profiles["writeoff_count"] / profiles["total_invoices"]
    profiles["partial_rate"]      = profiles["partial_count"]  / profiles["total_invoices"]
    profiles["recovery_rate"]     = (
        profiles["total_collected"] / profiles["total_invoiced"].replace(0, np.nan)
    ).fillna(0)
    profiles["low_recovery_rate"] = 1 - profiles["recovery_rate"]

    # Normalise avg_days_late to 0-1 (cap at 90 days)
    profiles["days_late_norm"] = (profiles["avg_days_late"] / 90).clip(upper=1)

    # Composite risk score 0-100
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
    return "🟢 Low Risk"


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
    enriched["risk_score"]     = enriched["risk_score"].fillna(0)
    enriched["risk_label"]     = enriched["risk_label"].fillna("🟢 Low Risk (No History)")
    enriched["defaulter_flag"] = (
        enriched["defaulter_flag"]
        .fillna(False)
        .infer_objects(copy=False)
    )
    return enriched


if __name__ == "__main__":
    from data_ingestor import load_data
    current, historical = load_data()

    profiles = build_payer_profiles(historical)
    print("=== PAYER RISK PROFILES ===")
    print(profiles[["account_name", "total_invoices", "writeoff_rate",
                     "avg_days_late", "recovery_rate", "risk_score", "risk_label"
                     ]].sort_values("risk_score", ascending=False).to_string(index=False))

    enriched = enrich_current_with_risk(current, profiles)
    print("\n=== CURRENT WITH RISK ===")
    print(enriched[["invoice_id", "account_name", "outstanding",
                     "aging_days", "risk_score", "risk_label"]].head(15).to_string(index=False))