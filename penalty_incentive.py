"""
Task 1.3 – Penalty & Incentive Calculation Engine
Business rules per BRD:
  • Early Bird Incentive : if paid before 30-day bucket (aging_days < 0 still ok)
  • Late Fee Penalty     : applied once 45-day threshold is breached
"""

import pandas as pd

# ── Config (can be externalised later) ───────────────────────────────────────
INCENTIVE_THRESHOLD_DAYS = 30     # Pay before 30 days → eligible for incentive
PENALTY_THRESHOLD_DAYS   = 45     # After 45 days → penalty kicks in
INCENTIVE_RATE           = 0.02   # 2% of outstanding
PENALTY_RATE             = 0.02   # 2% of outstanding per BRD


def apply_financials(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds columns:
        incentive_amount  – discount offered if paid immediately (only when aging < 30)
        penalty_amount    – penalty charged when aging > 45
        net_payable       – outstanding ± adjustments
        financial_note    – human-readable note for the AI message
    """
    df = df.copy()

    df["incentive_amount"] = 0.0
    df["penalty_amount"]   = 0.0

    # Incentive: only for unpaid/partially paid invoices still under 30 days
    incentive_mask = (
        (df["aging_days"] < INCENTIVE_THRESHOLD_DAYS) &
        (df["outstanding"] > 0)
    )
    df.loc[incentive_mask, "incentive_amount"] = (
        df.loc[incentive_mask, "outstanding"] * INCENTIVE_RATE
    ).round(2)

    # Penalty: overdue beyond 45 days and still has outstanding balance
    penalty_mask = (
        (df["aging_days"] >= PENALTY_THRESHOLD_DAYS) &
        (df["outstanding"] > 0)
    )
    df.loc[penalty_mask, "penalty_amount"] = (
        df.loc[penalty_mask, "outstanding"] * PENALTY_RATE
    ).round(2)

    # Net payable
    df["net_payable"] = (
        df["outstanding"] - df["incentive_amount"] + df["penalty_amount"]
    ).round(2)

    # Human-readable note
    df["financial_note"] = df.apply(_financial_note, axis=1)

    return df


def _financial_note(row) -> str:
    if row["outstanding"] <= 0:
        return "Fully settled."
    if row["incentive_amount"] > 0:
        return (
            f"Pay ₹{row['net_payable']:,.0f} now and save ₹{row['incentive_amount']:,.0f} "
            f"(2% early-payment discount, valid until 30-day mark)."
        )
    if row["penalty_amount"] > 0:
        return (
            f"A late fee of ₹{row['penalty_amount']:,.0f} (2%) has been applied. "
            f"Total now due: ₹{row['net_payable']:,.0f}."
        )
    return f"Outstanding: ₹{row['outstanding']:,.0f}. No penalty yet."


if __name__ == "__main__":
    from data_ingestor import load_data
    from defaulter_scoring import build_payer_profiles, enrich_current_with_risk

    current, historical = load_data("POC_Sample_Data.xlsx")
    profiles = build_payer_profiles(historical)
    enriched = enrich_current_with_risk(current, profiles)
    result   = apply_financials(enriched)

    cols = ["invoice_id", "account_name", "outstanding", "aging_days",
            "incentive_amount", "penalty_amount", "net_payable", "financial_note"]
    print(result[cols].head(20).to_string(index=False))