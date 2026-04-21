"""
Task 1.4 – Smart Queue Prioritization
Ranks the defaulter queue by:
  1. Aging bucket (60+ > 45-60 > 30-45 > <30)
  2. Outstanding amount
  3. Risk score (defaulter flag from historical analysis)
Also assigns the recommended outreach channel per BRD rules.
"""

import pandas as pd

from reminder_strategy import build_strategy_context


# ── Aging bucket definitions ──────────────────────────────────────────────────
def _aging_bucket(days: int) -> str:
    if days >= 60:  return "60+ Days"
    if days >= 45:  return "45-60 Days"
    if days >= 30:  return "30-45 Days"
    return "<30 Days"

BUCKET_ORDER = {"60+ Days": 0, "45-60 Days": 1, "30-45 Days": 2, "<30 Days": 3}

# ── Outreach channel logic (BRD section 3B) ───────────────────────────────────
def build_priority_queue(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the enriched + financials DataFrame and returns the sorted queue
    with only actionable rows (outstanding > 0).
    """
    df = df.copy()

    # Filter: only rows with money still owed
    queue = df[df["outstanding"] > 0].copy()

    # Derived columns
    queue["aging_bucket"] = queue["aging_days"].apply(_aging_bucket)
    queue["bucket_sort"] = queue["aging_bucket"].map(BUCKET_ORDER)

    strategy_df = pd.DataFrame(
        queue.apply(
            lambda row: build_strategy_context(
                outstanding=float(row["outstanding"]),
                aging_days=int(row["aging_days"]),
                risk_label=str(row.get("risk_label", "")),
                risk_score=float(row.get("risk_score", 0) or 0),
                defaulter_flag=bool(row.get("defaulter_flag", False)),
                reminders_sent=0,
            ),
            axis=1,
        ).tolist()
    )
    queue = pd.concat([queue.reset_index(drop=True), strategy_df], axis=1)
    queue["recommended_channel"] = queue["next_channel"]

    # Sort: bucket first, then outstanding descending, then risk score descending
    queue = queue.sort_values(
        by=["bucket_sort", "outstanding", "risk_score"],
        ascending=[True, False, False]
    ).reset_index(drop=True)

    queue["queue_rank"] = queue.index + 1

    return queue


DISPLAY_COLS = [
    "queue_rank", "invoice_id", "account_name", "payer_category",
    "location", "aging_days", "aging_bucket", "outstanding",
    "net_payable", "risk_label", "defaulter_flag",
    "recommended_channel", "financial_note"
]


if __name__ == "__main__":
    from data_ingestor import load_data
    from defaulter_scoring import build_payer_profiles, enrich_current_with_risk
    from penalty_incentive import apply_financials

    current, historical = load_data("POC_Sample_Data.xlsx")
    profiles = build_payer_profiles(historical)
    enriched = enrich_current_with_risk(current, profiles)
    with_fin = apply_financials(enriched)
    queue    = build_priority_queue(with_fin)

    print(f"Total actionable invoices in queue: {len(queue)}")
    print(f"\nTop 20 priority accounts:\n")
    print(queue[DISPLAY_COLS].head(20).to_string(index=False))
    print(f"\nBucket breakdown:")
    print(queue["aging_bucket"].value_counts().to_string())
    print(f"\nChannel breakdown:")
    print(queue["recommended_channel"].value_counts().to_string())
