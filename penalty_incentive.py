"""
Task 1.3 - Penalty & Incentive Calculation Engine

Penalties are automatic rule-based late fees. Incentives are only included in
queue financials after CFO approval has been written to the invoices table.
"""

import pandas as pd


INCENTIVE_THRESHOLD_DAYS = 30
PENALTY_THRESHOLD_DAYS = 45
INCENTIVE_RATE = 0.02
PENALTY_RATE = 0.02


def apply_financials(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds columns:
        recommended_incentive_amount - rule recommendation, not exposed as approved
        incentive_amount             - approved discount amount only
        penalty_amount               - automatic late fee after threshold
        net_payable                  - outstanding minus approved discount plus penalty
        financial_note               - human-readable note for the AI message
    """
    df = df.copy()

    df["recommended_incentive_amount"] = 0.0
    df["incentive_amount"] = 0.0
    df["penalty_amount"] = 0.0

    incentive_mask = (
        (df["aging_days"] < INCENTIVE_THRESHOLD_DAYS)
        & (df["outstanding"] > 0)
    )
    df.loc[incentive_mask, "recommended_incentive_amount"] = (
        df.loc[incentive_mask, "outstanding"] * INCENTIVE_RATE
    ).round(2)

    if "incentive_approved" not in df.columns:
        df["incentive_approved"] = 0
    if "approved_discount_pct" not in df.columns:
        df["approved_discount_pct"] = 0.0
    if "approved_discount_amount" not in df.columns:
        df["approved_discount_amount"] = 0.0

    approved_mask = df["incentive_approved"].fillna(0).astype(int) == 1
    df.loc[approved_mask, "incentive_amount"] = (
        df.loc[approved_mask, "approved_discount_amount"].fillna(0).astype(float)
    ).round(2)

    penalty_mask = (
        (df["aging_days"] >= PENALTY_THRESHOLD_DAYS)
        & (df["outstanding"] > 0)
    )
    df.loc[penalty_mask, "penalty_amount"] = (
        df.loc[penalty_mask, "outstanding"] * PENALTY_RATE
    ).round(2)

    df["net_payable"] = (
        df["outstanding"] - df["incentive_amount"] + df["penalty_amount"]
    ).round(2)

    df["financial_note"] = df.apply(_financial_note, axis=1)
    return df


def _financial_note(row) -> str:
    if row["outstanding"] <= 0:
        return "Fully settled."
    if int(row.get("incentive_approved", 0) or 0) == 1 and row["incentive_amount"] > 0:
        pct = float(row.get("approved_discount_pct", 0) or 0)
        return (
            f"Pay INR {row['net_payable']:,.0f} now and save INR {row['incentive_amount']:,.0f} "
            f"({pct:g}% approved discount)."
        )
    if row["penalty_amount"] > 0:
        return (
            f"A late fee of INR {row['penalty_amount']:,.0f} (2%) has been applied. "
            f"Total now due: INR {row['net_payable']:,.0f}."
        )
    return f"Outstanding: INR {row['outstanding']:,.0f}. No penalty yet."


if __name__ == "__main__":
    from data_ingestor import load_data
    from defaulter_scoring import build_payer_profiles, enrich_current_with_risk

    current, historical = load_data("POC_Sample_Data.xlsx")
    profiles = build_payer_profiles(historical)
    enriched = enrich_current_with_risk(current, profiles)
    result = apply_financials(enriched)

    cols = [
        "invoice_id",
        "account_name",
        "outstanding",
        "aging_days",
        "incentive_approved",
        "incentive_amount",
        "penalty_amount",
        "net_payable",
        "financial_note",
    ]
    print(result[cols].head(20).to_string(index=False))
