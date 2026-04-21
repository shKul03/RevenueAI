"""
Main Pipeline – Smart Revenue Collection POC
Orchestrates tasks 1.1 → 3 and outputs final_queue.csv.

Usage:
    python main.py
    python main.py --no-ai          # skip AI message generation
    python main.py --top 10         # generate messages for top 10
    python main.py --no-tasks       # skip auto task creation
"""

import argparse
import sys
import pandas as pd
from datetime import date

sys.stdout.reconfigure(encoding='utf-8')

from data_ingestor       import load_data
from defaulter_scoring   import build_payer_profiles, enrich_current_with_risk
from penalty_incentive   import apply_financials
from queue_prioritiser   import build_priority_queue
from message_generator   import generate_messages_for_queue
from interactions       import (
    get_last_reminder_date,
    get_reminder_count,
    init_interactions_db,
    log_reminder_sent,
)
from response_triage     import schedule_next_reminder
from task_management     import (
    create_tasks_from_triage,
    check_and_escalate_open_tasks,
    get_open_tasks,
    get_tasks_by_invoice,
    init_db,
)


def run_pipeline(
    generate_ai_messages: bool = True,
    top_n_messages: int = 5,
    auto_create_tasks: bool = True,
) -> pd.DataFrame:

    print("\n" + "=" * 60)
    print("  SMART REVENUE COLLECTION - POC PIPELINE")
    print("=" * 60)

    # Changed to initialize interaction logging alongside task storage at startup.
    init_db()
    init_interactions_db()

    # ── 1.1 Ingest ────────────────────────────────────────────────
    print("\n[1.1] Loading & standardising data from SQLite...")
    current, historical = load_data()
    print(f"      Current invoices  : {len(current)}")
    print(f"      Historical records: {len(historical)}")

    # ── 1.2 Defaulter scoring ─────────────────────────────────────
    print("\n[1.2] Building payer risk profiles...")
    profiles = build_payer_profiles(historical)
    enriched = enrich_current_with_risk(current, profiles)

    high_risk = profiles[profiles["risk_score"] >= 75]
    chronic   = profiles[(profiles["risk_score"] >= 50) & (profiles["risk_score"] < 75)]
    print(f"      Payers analysed        : {len(profiles)}")
    print(f"      High Default Risk (75+): {len(high_risk)}")
    print(f"      Chronic Delayers (50+) : {len(chronic)}")
    for _, p in profiles[profiles["risk_score"] >= 50].sort_values("risk_score", ascending=False).iterrows():
        print(f"        {p['risk_label']}  {p['account_name']}  score={p['risk_score']}")

    # ── 1.3 Penalties & incentives ────────────────────────────────
    print("\n[1.3] Calculating penalties & incentives...")
    with_fin = apply_financials(enriched)
    print(f"      Invoices with penalty  : {(with_fin['penalty_amount'] > 0).sum()}")
    print(f"      Invoices with incentive: {(with_fin['incentive_amount'] > 0).sum()}")

    # ── 1.4 Smart queue ───────────────────────────────────────────
    print("\n[1.4] Building priority queue...")
    queue = build_priority_queue(with_fin)
    print(f"      Total actionable invoices: {len(queue)}")
    for bucket, count in queue["aging_bucket"].value_counts().items():
        total = queue[queue["aging_bucket"] == bucket]["outstanding"].sum()
        print(f"        {bucket:15s}: {count:3d} invoices | Rs.{total:,.0f} outstanding")

    # ── 2.1 AI messages ───────────────────────────────────────────
    if generate_ai_messages:
        print(f"\n[2.1] Generating AI messages for top {top_n_messages} queue entries...")
        messages = generate_messages_for_queue(queue, top_n=top_n_messages)
        queue = queue.merge(
            messages[["invoice_id", "channel_used", "ai_message"]],
            on="invoice_id", how="left"
        )
        print(f"      Messages generated: {messages['ai_message'].notna().sum()}")
    else:
        queue["channel_used"] = queue["recommended_channel"]
        queue["ai_message"]   = "[AI message generation skipped]"

    # ── 2.3 Reminder scheduling ───────────────────────────────────
    print("\n[2.3] Attaching reminder schedule...")
    # Changed to source reminder history from the interactions table instead of hardcoded defaults.
    queue["reminders_sent"] = queue["invoice_id"].apply(get_reminder_count)
    queue["last_reminder_date"] = queue["invoice_id"].apply(get_last_reminder_date)
    schedules = queue.apply(
        lambda row: schedule_next_reminder(
            int(row["aging_days"]),
            reminders_sent=int(row["reminders_sent"]),
            last_reminder_date=row["last_reminder_date"],
            outstanding=float(row["outstanding"]),
            risk_label=str(row.get("risk_label", "")),
            risk_score=float(row.get("risk_score", 0) or 0),
            defaulter_flag=bool(row.get("defaulter_flag", False)),
        ),
        axis=1,
    )
    queue["next_channel"]        = schedules.apply(lambda s: s["channel"])
    queue["next_reminder_date"]  = schedules.apply(lambda s: s["next_scheduled_date"])
    queue["reminder_send_today"] = schedules.apply(lambda s: s["send_today"])
    queue["next_action"]         = schedules.apply(lambda s: s["next_action"])
    queue["manual_follow_up_required"] = schedules.apply(lambda s: s["manual_follow_up_required"])
    queue["reminder_reason"]     = schedules.apply(lambda s: s["reason"])

    # Changed to persist outbound reminder events for invoices scheduled to send today.
    for _, row in queue[queue["reminder_send_today"]].iterrows():
        log_reminder_sent(
            invoice_id=row["invoice_id"],
            account_name=row["account_name"],
            channel=row["next_channel"],
            message_text=row["ai_message"],
        )

    # ── 3. Task management ────────────────────────────────────────
    if auto_create_tasks:
        print("\n[3.0] Auto-creating tasks for escalated invoices...")
        tasks_created = 0

        # Auto-create Field Visit tasks for invoices 50+ days overdue
        # with high/chronic risk that don't already have an open task
        # from task_management import get_tasks_by_invoice
        escalated = queue[
            (queue["aging_days"] >= 50) &
            (queue["outstanding"] > 0)
        ]

        for _, row in escalated.iterrows():
            existing = get_tasks_by_invoice(row["invoice_id"])
            open_tasks = [t for t in existing if t["status"] in ("Open", "In Progress")]
            if open_tasks:
                continue  # already has an active task

            # Build a minimal triage result to drive task creation
            triage_result = {
                "create_task": True,
                "task_type":   "Field Visit" if row["aging_days"] >= 60 else "Follow-Up Call",
                "next_action": (
                    f"Invoice {row['invoice_id']} is {int(row['aging_days'])}d overdue. "
                    f"Outstanding: Rs.{row['outstanding']:,.0f}. {row['risk_label']}. "
                    f"Recommended channel: {row['recommended_channel']}."
                ),
                "escalate": True,
            }
            task_id = create_tasks_from_triage(
                invoice_id=row["invoice_id"],
                account_name=row["account_name"],
                triage_result=triage_result,
                aging_days=int(row["aging_days"]),
            )
            if task_id:
                tasks_created += 1

        # Also run escalation check on all existing open tasks
        newly_escalated = check_and_escalate_open_tasks(queue)
        print(f"      Tasks auto-created : {tasks_created}")
        print(f"      Tasks auto-escalated: {newly_escalated}")

        open_tasks = get_open_tasks()
        print(f"      Total open tasks   : {len(open_tasks)}")

    # ── Save output ───────────────────────────────────────────────
    output_path = "final_queue.csv"
    queue.to_csv(output_path, index=False)
    print(f"\n  Pipeline complete. Queue saved to: {output_path}")
    print(f"  Total rows: {len(queue)} | As of: {date.today()}\n")

    return queue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top",      type=int, default=5)
    parser.add_argument("--no-ai",    action="store_true")
    parser.add_argument("--no-tasks", action="store_true")
    args = parser.parse_args()

    queue = run_pipeline(
        generate_ai_messages=not args.no_ai,
        top_n_messages=args.top,
        auto_create_tasks=not args.no_tasks,
    )

    print("\n-- TOP 10 PRIORITY QUEUE --")
    cols = ["queue_rank", "invoice_id", "account_name", "aging_bucket",
            "outstanding", "net_payable", "risk_label", "recommended_channel"]
    print(queue[cols].head(10).to_string(index=False))
