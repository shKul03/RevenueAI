"""
Main Pipeline – Smart Revenue Collection POC
Orchestrates all tasks 1.1 → 2.3 and outputs final_queue.csv for the dashboard.

Usage:
    python main.py
    python main.py --data path/to/data.xlsx --top 10
"""

import argparse
import pandas as pd
from datetime import date

from data_ingestor      import load_data
from defaulter_scoring   import build_payer_profiles, enrich_current_with_risk
from penalty_incentive   import apply_financials
from queue_prioritiser import build_priority_queue, DISPLAY_COLS
from message_generator import generate_messages_for_queue
from response_triage     import classify_response, triage_action, schedule_next_reminder


def run_pipeline(data_path: str = "POC_Sample_Data.xlsx",
                 generate_ai_messages: bool = True,
                 top_n_messages: int = 5) -> pd.DataFrame:

    print("\n" + "="*60)
    print("  SMART REVENUE COLLECTION – POC PIPELINE")
    print("="*60)

    # ── 1.1 Ingest ────────────────────────────────────────────────
    print("\n[1.1] Loading & standardising data...")
    current, historical = load_data(data_path)
    print(f"      Current invoices : {len(current)}")
    print(f"      Historical records: {len(historical)}")

    # ── 1.2 Defaulter scoring ─────────────────────────────────────
    print("\n[1.2] Building payer risk profiles...")
    profiles = build_payer_profiles(historical)
    enriched = enrich_current_with_risk(current, profiles)
    high_risk = profiles[profiles["risk_score"] >= 50]
    print(f"      Payers analysed  : {len(profiles)}")
    print(f"      High-risk payers : {len(high_risk)}")
    for _, p in high_risk.iterrows():
        print(f"        • {p['account_name']:30s} score={p['risk_score']} {p['risk_label']}")

    # ── 1.3 Penalties & incentives ────────────────────────────────
    print("\n[1.3] Calculating penalties & incentives...")
    with_fin = apply_financials(enriched)
    penalty_count   = (with_fin["penalty_amount"] > 0).sum()
    incentive_count = (with_fin["incentive_amount"] > 0).sum()
    print(f"      Invoices with penalty  : {penalty_count}")
    print(f"      Invoices with incentive: {incentive_count}")

    # ── 1.4 Smart queue ───────────────────────────────────────────
    print("\n[1.4] Building priority queue...")
    queue = build_priority_queue(with_fin)
    print(f"      Total actionable invoices: {len(queue)}")
    print(f"      Bucket breakdown:")
    for bucket, count in queue["aging_bucket"].value_counts().items():
        total_outstanding = queue[queue["aging_bucket"] == bucket]["outstanding"].sum()
        print(f"        {bucket:15s}: {count:3d} invoices | ₹{total_outstanding:,.0f} outstanding")

    # ── 2.1 AI messages ───────────────────────────────────────────
    if generate_ai_messages:
        print(f"\n[2.1] Generating AI messages for top {top_n_messages} queue entries...")
        messages = generate_messages_for_queue(queue, top_n=top_n_messages)
        queue = queue.merge(messages[["invoice_id", "channel_used", "ai_message"]],
                            on="invoice_id", how="left")
        print(f"      Messages generated: {messages['ai_message'].notna().sum()}")
    else:
        queue["channel_used"] = queue["recommended_channel"]
        queue["ai_message"]   = "[AI message generation skipped]"

    # ── Add scheduling columns ────────────────────────────────────
    print("\n[2.3] Attaching reminder schedule...")
    schedules = queue["aging_days"].apply(
        lambda d: schedule_next_reminder(d, reminders_sent=0, last_reminder_date=None)
    )
    queue["next_channel"]          = schedules.apply(lambda s: s["channel"])
    queue["next_reminder_date"]    = schedules.apply(lambda s: s["next_scheduled_date"])
    queue["reminder_send_today"]   = schedules.apply(lambda s: s["send_today"])

    # ── Save output ───────────────────────────────────────────────
    output_path = "final_queue.csv"
    queue.to_csv(output_path, index=False)
    print(f"\n✅  Pipeline complete. Queue saved to: {output_path}")
    print(f"    Total rows: {len(queue)} | As of: {date.today()}\n")

    return queue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     default="POC_Sample_Data.xlsx")
    parser.add_argument("--top",      type=int, default=5,
                        help="Number of AI messages to generate")
    parser.add_argument("--no-ai",    action="store_true",
                        help="Skip AI message generation (faster, offline)")
    args = parser.parse_args()

    queue = run_pipeline(
        data_path=args.data,
        generate_ai_messages=not args.no_ai,
        top_n_messages=args.top,
    )

    print("\n── TOP 10 PRIORITY QUEUE ──")
    cols = ["queue_rank", "invoice_id", "account_name", "aging_bucket",
            "outstanding", "net_payable", "risk_label", "recommended_channel"]
    print(queue[cols].head(10).to_string(index=False))