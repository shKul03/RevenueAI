"""
Task 4 – Terminal Dashboard
Apex Care Multispeciality Hospital – Smart Revenue Collection POC

Run:    python dashboard.py

On startup the full pipeline is executed with AI message generation
disabled (fast mode). AI messages are generated on-demand in view [4].
"""

import os
import sys
from datetime import date

# ── Encoding fix (Windows): reconfigure stdout to UTF-8 so that the ₹ symbol
# and other Unicode characters render correctly instead of raising
# UnicodeEncodeError with the default charmap/cp1252 codec.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Import pipeline modules ───────────────────────────────────────────────────
# All imports are deferred to main() so startup errors surface clearly.

# ── Terminal helpers ──────────────────────────────────────────────────────────

W = 118  # comfortable terminal column width


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def hr(char: str = "─", width: int = W) -> None:
    print(char * width)


def hdr_box(title: str, subtitle: str = "") -> None:
    """Renders a double-line box header."""
    clear()
    print("╔" + "═" * (W - 2) + "╗")
    top = "  APEX CARE MULTISPECIALITY HOSPITAL  │  SMART REVENUE COLLECTION POC  "
    print("║" + top.center(W - 2) + "║")
    print("╠" + "═" * (W - 2) + "╣")
    print("║" + f"  {title}".ljust(W - 2) + "║")
    if subtitle:
        print("║" + f"  {subtitle}".ljust(W - 2) + "║")
    print("╚" + "═" * (W - 2) + "╝")
    print()


def pause() -> None:
    input("\n  Press ENTER to return to the main menu...")


def trunc(s, n: int) -> str:
    s = str(s) if s is not None else ""
    return s[: n - 1] + "…" if len(s) > n else s


def fmt_inr(val) -> str:
    try:
        return f"₹{float(val):>12,.0f}"
    except Exception:
        return " " * 6 + "N/A"


def fmt_pct(val) -> str:
    try:
        return f"{float(val) * 100:5.1f}%"
    except Exception:
        return "  N/A"


def days_since(date_str: str) -> int:
    try:
        return max(0, (date.today() - date.fromisoformat(date_str)).days)
    except Exception:
        return 0


def risk_badge(label: str) -> str:
    badges = {
        "High Default Risk":    "🔴 High Default Risk   ",
        "Chronic Delayer":      "🟠 Chronic Delayer     ",
        "Partial Payer":        "🟡 Partial Payer       ",
        "Low Risk":             "🟢 Low Risk            ",
        "Low Risk (No History)":"🟢 Low Risk (No Hist.) ",
    }
    return badges.get(label, f"   {label:<20}")


def esc_badge(flag) -> str:
    return "⚠  YES" if int(flag) else "  no "


# ── View 1: Priority Queue ────────────────────────────────────────────────────

def view_priority_queue(queue) -> None:
    hdr_box(
        "[ 1 ]  PRIORITY QUEUE",
        f"Top 20 invoices by aging bucket → outstanding amount  │  As of {date.today()}"
    )

    top20 = queue.head(20)
    if top20.empty:
        print("  No actionable invoices found.")
        pause()
        return

    # Column widths
    C = {
        "rank":    4,  "invoice":  14, "account":  28,
        "bucket": 12,  "aging":     6, "outstanding": 15,
        "net":    15,  "risk":     23, "channel":  22,
    }

    def col_hdr():
        return (
            f"{'#':>{C['rank']}}  "
            f"{'Invoice ID':<{C['invoice']}}  "
            f"{'Account Name':<{C['account']}}  "
            f"{'Aging Bucket':<{C['bucket']}}  "
            f"{'Days':>{C['aging']}}  "
            f"{'Outstanding':>{C['outstanding']}}  "
            f"{'Net Payable':>{C['net']}}  "
            f"{'Risk Label':<{C['risk']}}  "
            f"{'Recommended Channel':<{C['channel']}}"
        )

    hr("─")
    print(col_hdr())
    hr("─")

    for _, row in top20.iterrows():
        rank    = int(row.get("queue_rank", 0))
        inv     = trunc(row.get("invoice_id",       ""), C["invoice"])
        acct    = trunc(row.get("account_name",     ""), C["account"])
        bucket  = trunc(row.get("aging_bucket",     ""), C["bucket"])
        aging   = int(row.get("aging_days",         0))
        outst   = float(row.get("outstanding",      0))
        net     = float(row.get("net_payable",      outst))
        rlabel  = trunc(row.get("risk_label",       ""), C["risk"])
        channel = trunc(row.get("recommended_channel", ""), C["channel"])

        # Colour-code aging: intense rows come first, lighter colour for fresher
        marker = "  " if aging < 30 else ("› " if aging < 50 else "»›")

        print(
            f"{marker}{rank:>{C['rank']}}  "
            f"{inv:<{C['invoice']}}  "
            f"{acct:<{C['account']}}  "
            f"{bucket:<{C['bucket']}}  "
            f"{aging:>{C['aging']}}  "
            f"{fmt_inr(outst):>{C['outstanding']}}  "
            f"{fmt_inr(net):>{C['net']}}  "
            f"{rlabel:<{C['risk']}}  "
            f"{channel:<{C['channel']}}"
        )

    hr("─")
    total_outstanding = queue["outstanding"].sum()
    total_net         = queue["net_payable"].sum() if "net_payable" in queue.columns else total_outstanding
    bucket_counts     = queue["aging_bucket"].value_counts()

    print(
        f"\n  TOTAL ACTIONABLE: {len(queue)} invoices  │  "
        f"Outstanding: {fmt_inr(total_outstanding).strip()}  │  "
        f"Net Payable: {fmt_inr(total_net).strip()}"
    )
    print("\n  BUCKET SUMMARY:")
    for b, cnt in [("60+ Days","60+ Days"), ("45-60 Days","45-60 Days"),
                   ("30-45 Days","30-45 Days"), ("<30 Days","<30 Days")]:
        count = bucket_counts.get(b, 0)
        bar   = "█" * min(count, 40)
        print(f"    {b:<14}  {bar:<42}  {count:>3} invoices")

    pause()


# ── View 2: Payer Risk Profiles ───────────────────────────────────────────────

def view_payer_profiles(profiles) -> None:
    hdr_box(
        "[ 2 ]  PAYER RISK PROFILES",
        f"All payers ranked by risk score (descending)  │  {len(profiles)} payers analysed"
    )

    if profiles.empty:
        print("  No payer profiles available.")
        pause()
        return

    sorted_p = profiles.sort_values("risk_score", ascending=False)

    C = {
        "account": 32, "score":  7, "label": 23,
        "writeoff": 9, "recovery": 9, "avg_late": 9, "total_inv": 9,
    }

    def col_hdr():
        return (
            f"  {'Account Name':<{C['account']}}  "
            f"{'Score':>{C['score']}}  "
            f"{'Risk Label':<{C['label']}}  "
            f"{'Write-Off%':>{C['writeoff']}}  "
            f"{'Recovery%':>{C['recovery']}}  "
            f"{'Avg Days Late':>{C['avg_late']}}  "
            f"{'Invoices':>{C['total_inv']}}"
        )

    hr("─")
    print(col_hdr())
    hr("─")

    for _, row in sorted_p.iterrows():
        acct     = trunc(row.get("account_name",   ""), C["account"])
        score    = float(row.get("risk_score",      0))
        label    = trunc(row.get("risk_label",      ""), C["label"])
        writeoff = float(row.get("writeoff_rate",   0))
        recovery = float(row.get("recovery_rate",   0))
        avg_late = float(row.get("avg_days_late",   0))
        total    = int(row.get("total_invoices",    0))

        # Score bar (max 100 → 20 chars)
        bar_len = int(score / 5)
        bar     = "█" * bar_len + "░" * (20 - bar_len)

        print(
            f"  {acct:<{C['account']}}  "
            f"{score:>{C['score']}.1f}  "
            f"{label:<{C['label']}}  "
            f"{fmt_pct(writeoff):>{C['writeoff']}}  "
            f"{fmt_pct(recovery):>{C['recovery']}}  "
            f"{avg_late:>{C['avg_late']}.1f}  "
            f"{total:>{C['total_inv']}}"
        )
        print(f"  {'':>{C['account']}}  [{bar}]")

    hr("─")
    high_risk = (profiles["risk_score"] >= 75).sum()
    chronic   = ((profiles["risk_score"] >= 50) & (profiles["risk_score"] < 75)).sum()
    print(f"\n  High Default Risk: {high_risk}  │  Chronic Delayer: {chronic}  "
          f"│  Low Risk: {(profiles['risk_score'] < 25).sum()}")

    pause()


# ── View 3: Open Tasks ────────────────────────────────────────────────────────

def view_open_tasks() -> None:
    from task_management import get_open_tasks

    hdr_box(
        "[ 3 ]  OPEN & IN-PROGRESS TASKS",
        "All tasks from SQLite  │  Escalated first, then oldest first"
    )

    tasks = get_open_tasks()

    if not tasks:
        print("  ✅  No open or in-progress tasks found.")
        pause()
        return

    C = {
        "task_id": 12, "invoice": 14, "account": 28,
        "type":    24, "status":  12, "assigned": 22,
        "days":     7, "esc":      6,
    }

    def col_hdr():
        return (
            f"  {'Task ID':<{C['task_id']}}  "
            f"{'Invoice':<{C['invoice']}}  "
            f"{'Account':<{C['account']}}  "
            f"{'Task Type':<{C['type']}}  "
            f"{'Status':<{C['status']}}  "
            f"{'Assigned To':<{C['assigned']}}  "
            f"{'Days Open':>{C['days']}}  "
            f"{'Esc?':>{C['esc']}}"
        )

    hr("─")
    print(col_hdr())
    hr("─")

    for t in tasks:
        esc      = int(t.get("escalation_flag", 0))
        prefix   = "⚠  " if esc else "   "
        task_id  = trunc(t["task_id"],     C["task_id"])
        invoice  = trunc(t["invoice_id"],  C["invoice"])
        account  = trunc(t["account_name"],C["account"])
        ttype    = trunc(t["task_type"],   C["type"])
        status   = trunc(t["status"],      C["status"])
        assigned = trunc(t.get("assigned_to", "Unassigned"), C["assigned"])
        d_open   = days_since(t.get("created_date", date.today().isoformat()))
        esc_lbl  = esc_badge(esc)

        print(
            f"{prefix}{task_id:<{C['task_id']}}  "
            f"{invoice:<{C['invoice']}}  "
            f"{account:<{C['account']}}  "
            f"{ttype:<{C['type']}}  "
            f"{status:<{C['status']}}  "
            f"{assigned:<{C['assigned']}}  "
            f"{d_open:>{C['days']}}  "
            f"{esc_lbl:>{C['esc']}}"
        )

    hr("─")
    esc_count  = sum(1 for t in tasks if t.get("escalation_flag"))
    ip_count   = sum(1 for t in tasks if t["status"] == "In Progress")
    print(f"\n  Total: {len(tasks)}  │  In Progress: {ip_count}  │  Escalated: {esc_count}")

    # Show audit log detail for escalated tasks
    escalated = [t for t in tasks if t.get("escalation_flag")]
    if escalated:
        print("\n  ── ESCALATED TASK AUDIT LOGS ──")
        for t in escalated:
            print(f"\n  {t['task_id']}  {t['account_name']}  [{t['invoice_id']}]")
            for line in t.get("audit_log", "").split("\n"):
                if line.strip():
                    print(f"      {line}")

    pause()


# ── View 4: Generate AI Message ───────────────────────────────────────────────

def view_generate_ai_message(queue) -> None:
    hdr_box(
        "[ 4 ]  GENERATE AI REMINDER MESSAGE",
        "Calls Claude API to generate a contextual payment reminder"
    )

    if os.environ.get("ANTHROPIC_API_KEY", "").strip() == "":
        print("  ⚠  ANTHROPIC_API_KEY environment variable is not set.")
        print("     Export it before using this view:")
        print("       Windows:  $env:ANTHROPIC_API_KEY = 'sk-ant-...'")
        print("       Linux/Mac: export ANTHROPIC_API_KEY=sk-ant-...")
        pause()
        return

    print("  Available invoice IDs (top 10 in queue):")
    for _, row in queue.head(10).iterrows():
        print(
            f"    {int(row['queue_rank']):>2}.  "
            f"{row['invoice_id']:<16}  "
            f"{trunc(row['account_name'], 30):<30}  "
            f"Aging: {int(row['aging_days'])}d  "
            f"Outstanding: {fmt_inr(row['outstanding']).strip()}"
        )

    print()
    inv_id = input("  Enter Invoice ID (or ENTER to cancel): ").strip()
    if not inv_id:
        return

    match = queue[queue["invoice_id"].str.upper() == inv_id.upper()]
    if match.empty:
        print(f"\n  ✗  Invoice '{inv_id}' not found in the priority queue.")
        pause()
        return

    row = match.iloc[0]

    print(f"\n  Channel options:  email | sms | whatsapp")
    channel = input("  Enter channel [default: email]: ").strip().lower() or "email"
    if channel not in ("email", "sms", "whatsapp"):
        channel = "email"

    print(f"\n  Generating {channel.upper()} message for {row['invoice_id']} "
          f"({row['account_name']})...")
    print("  Please wait...\n")

    from message_generator import generate_reminder_message
    try:
        message = generate_reminder_message(row, channel)
    except Exception as e:
        print(f"  ✗  API error: {e}")
        pause()
        return

    hr("═")
    print(f"  INVOICE   : {row['invoice_id']}")
    print(f"  ACCOUNT   : {row['account_name']}  ({row.get('payer_category', '')})")
    print(f"  CHANNEL   : {channel.upper()}")
    print(f"  AGING     : {int(row['aging_days'])} days  │  Outstanding: "
          f"{fmt_inr(row['outstanding']).strip()}  │  Net Payable: "
          f"{fmt_inr(row.get('net_payable', row['outstanding'])).strip()}")
    hr("─")
    print()
    # Frame the message
    lines = message.split("\n")
    for line in lines:
        print(f"  {line}")
    print()
    hr("═")

    pause()


# ── View 5: Simulate Response / Triage ───────────────────────────────────────

def view_simulate_response(queue) -> None:
    from response_triage   import classify_response, triage_action
    from task_management   import create_tasks_from_triage

    hdr_box(
        "[ 5 ]  SIMULATE PAYER RESPONSE  →  TRIAGE",
        "Classify a payer response and auto-create a task if required"
    )

    print("  Available invoice IDs (top 10 in queue):")
    for _, row in queue.head(10).iterrows():
        print(
            f"    {int(row['queue_rank']):>2}.  "
            f"{row['invoice_id']:<16}  "
            f"{trunc(row['account_name'], 30):<30}  "
            f"Aging: {int(row['aging_days'])}d"
        )

    print()
    inv_id = input("  Enter Invoice ID (or ENTER to cancel): ").strip()
    if not inv_id:
        return

    match = queue[queue["invoice_id"].str.upper() == inv_id.upper()]
    if match.empty:
        # Still allow offline classification if invoice not in queue
        account_name = "Unknown"
        aging_days   = 0
        print(f"  ⚠  Invoice not found in queue. Proceeding with aging=0.")
    else:
        row          = match.iloc[0]
        account_name = row["account_name"]
        aging_days   = int(row["aging_days"])
        print(f"\n  Account  : {account_name}")
        print(f"  Aging    : {aging_days} days")
        print(f"  Outstanding: {fmt_inr(row['outstanding']).strip()}")

    print()
    print("  Sample responses:")
    print("    a) 'We will transfer the payment by Friday.'")
    print("    b) 'Your claim is missing the discharge summary, please resubmit.'")
    print("    c) 'We can pay 50% now and the rest next month.'")
    print("    d) (leave blank to simulate NO RESPONSE)")
    print()
    response_text = input("  Enter payer response text: ").strip()

    no_api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip() == ""
    if no_api_key and response_text:
        print("\n  ⚠  ANTHROPIC_API_KEY not set. Using keyword-based offline classification.\n")
        classification = _offline_classify(response_text)
    else:
        print("\n  Classifying response... (calling Claude API)")
        try:
            classification = classify_response(inv_id.upper(), response_text)
        except Exception as e:
            print(f"  ✗  API error: {e}")
            print("  Falling back to keyword-based classification.\n")
            classification = _offline_classify(response_text)

    action = triage_action(classification, aging_days)

    hr("═")
    print(f"  INVOICE  : {inv_id.upper()}")
    print(f"  ACCOUNT  : {account_name}")
    print(f"  RESPONSE : {repr(response_text) if response_text else '<empty / no response>'}")
    hr("─")
    cat_val  = classification.get("category", "Unknown")
    cat_str  = cat_val.value if hasattr(cat_val, "value") else str(cat_val)
    conf     = classification.get("confidence", 0.0)
    print(f"\n  ┌─ CLASSIFICATION ─────────────────────────────────────")
    print(f"  │  Category   : {cat_str}")
    print(f"  │  Confidence : {conf*100:.0f}%")
    print(f"  │  Summary    : {classification.get('summary', '')}")
    print(f"  │  Rec. Action: {classification.get('action_required', '')}")
    print(f"  └─────────────────────────────────────────────────────")
    print()
    print(f"  ┌─ TRIAGE ACTION ───────────────────────────────────────")
    print(f"  │  Reminder   : {action.get('reminder_status', '')}")
    print(f"  │  Next Step  : {action.get('next_action', '')}")
    print(f"  │  Escalate?  : {'Yes' if action.get('escalate') else 'No'}")
    create = action.get("create_task", False)
    ttype  = action.get("task_type", "") or ""
    print(f"  │  Create Task: {'Yes  →  ' + ttype if create else 'No'}")
    print(f"  └─────────────────────────────────────────────────────")

    if create:
        print()
        task_id = create_tasks_from_triage(
            invoice_id=inv_id.upper(),
            account_name=account_name,
            triage_result=action,
            aging_days=aging_days,
        )
        if task_id:
            print(f"  ✅  Task created automatically  →  Task ID: {task_id}")
        else:
            print("  ℹ   No task created (create_task returned None).")
    print()
    hr("═")

    pause()


def _offline_classify(response_text: str) -> dict:
    """
    Keyword-based fallback classifier used when the API key is unavailable.
    Covers demo scenarios without requiring a live API call.
    """
    from response_triage import ResponseCategory

    text = response_text.lower()

    if not text.strip():
        return {
            "category":        ResponseCategory.NO_RESPONSE,
            "confidence":      1.0,
            "summary":         "No response received.",
            "action_required": "Escalate. Update defaulter flag.",
        }
    if any(kw in text for kw in ["pay", "transfer", "settle", "will pay", "payment by"]):
        return {
            "category":        ResponseCategory.PAYMENT_COMMITMENT,
            "confidence":      0.85,
            "summary":         "Payer has indicated intent to pay.",
            "action_required": "Monitor. Resume if payment not received in 3 days.",
        }
    if any(kw in text for kw in ["missing", "dispute", "error", "wrong", "resubmit",
                                   "claim", "document", "billing", "incorrect"]):
        return {
            "category":        ResponseCategory.DISPUTED_ISSUE,
            "confidence":      0.85,
            "summary":         "Payer raised a dispute or documentation issue.",
            "action_required": "Create task to resolve billing/documentation issue.",
        }
    if any(kw in text for kw in ["50%", "partial", "half", "installment", "part",
                                   "some amount", "advance"]):
        return {
            "category":        ResponseCategory.PARTIAL_OFFER,
            "confidence":      0.80,
            "summary":         "Payer offered a partial payment or installment.",
            "action_required": "Create task. Review partial offer with finance head.",
        }
    return {
        "category":        ResponseCategory.UNKNOWN,
        "confidence":      0.50,
        "summary":         "Response could not be clearly classified.",
        "action_required": "Manual review required.",
    }


# ── Main menu ─────────────────────────────────────────────────────────────────

def main_menu(queue, profiles) -> None:
    while True:
        hdr_box(
            "MAIN MENU",
            f"Data loaded as of {date.today()}  │  "
            f"{len(queue)} actionable invoices  │  "
            f"{len(profiles)} payer profiles"
        )

        outstanding = queue["outstanding"].sum()
        net_pay     = queue["net_payable"].sum() if "net_payable" in queue.columns else outstanding
        hr("─")
        print(f"  TOTAL OUTSTANDING : {fmt_inr(outstanding).strip()}")
        print(f"  TOTAL NET PAYABLE : {fmt_inr(net_pay).strip()}")
        hr("─")
        print()

        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │                    VIEWS                            │")
        print("  ├─────────────────────────────────────────────────────┤")
        print("  │   1  │  Priority Queue                              │")
        print("  │   2  │  Payer Risk Profiles                         │")
        print("  │   3  │  Open Tasks                                  │")
        print("  │   4  │  Generate AI Message         (API key req.)  │")
        print("  │   5  │  Simulate Payer Response  →  Triage          │")
        print("  │   6  │  Exit                                        │")
        print("  └─────────────────────────────────────────────────────┘")
        print()

        choice = input("  Select view [1-6]: ").strip()

        if choice == "1":
            view_priority_queue(queue)
        elif choice == "2":
            view_payer_profiles(profiles)
        elif choice == "3":
            view_open_tasks()
        elif choice == "4":
            view_generate_ai_message(queue)
        elif choice == "5":
            view_simulate_response(queue)
        elif choice == "6":
            clear()
            print("\n  Goodbye. Revenue Collection POC session ended.\n")
            sys.exit(0)
        else:
            print("  ⚠  Invalid choice. Please enter a number between 1 and 6.")
            import time
            time.sleep(1)


# ── Bootstrap: load pipeline data on startup ──────────────────────────────────

def load_pipeline_data():
    """
    Runs the full pipeline (AI messages disabled for speed) and returns
    (queue_df, profiles_df).  Importing here keeps the top-level import
    block clean and surfaces any missing-dependency errors at startup.
    """
    from main              import run_pipeline
    from data_ingestor     import load_data
    from defaulter_scoring import build_payer_profiles

    clear()
    print("╔" + "═" * (W - 2) + "╗")
    print("║" + "  APEX CARE MULTISPECIALITY HOSPITAL  │  SMART REVENUE COLLECTION POC".center(W - 2) + "║")
    print("╚" + "═" * (W - 2) + "╝")
    print()
    print("  Initialising pipeline (AI message generation is OFF for fast startup)...")
    print("  To generate messages, use view [4] on-demand.\n")

    queue = run_pipeline(
        data_path            = "POC_Sample_Data.xlsx",
        generate_ai_messages = False,
    )

    # Build standalone profiles DataFrame for view 2
    print("  Loading payer risk profiles...")
    _, historical = load_data("POC_Sample_Data.xlsx")
    profiles      = build_payer_profiles(historical)

    # Seed task_management DB schema (no-op if already exists)
    from task_management import init_db, check_and_escalate_open_tasks
    init_db()

    # Auto-escalate any open tasks whose invoice is now 50+ days old
    escalated = check_and_escalate_open_tasks(queue_df=queue)
    if escalated:
        print(f"  ⚠  Auto-escalated {escalated} task(s) for aging >= 50 days.")

    print(f"\n  ✅  Pipeline ready.  {len(queue)} actionable invoices loaded.\n")
    input("  Press ENTER to open the dashboard...")

    return queue, profiles


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        queue, profiles = load_pipeline_data()
        main_menu(queue, profiles)
    except FileNotFoundError as e:
        print(f"\n  ✗  Data file not found: {e}")
        print("     Ensure POC_Sample_Data.xlsx is in the working directory.")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n  Session interrupted. Goodbye.\n")
        sys.exit(0)
    except Exception as e:
        import traceback
        print(f"\n  ✗  Unexpected error during startup:\n")
        traceback.print_exc()
        sys.exit(1)
