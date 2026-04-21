"""
Tasks 2.2 & 2.3 – Response Classification, Triaging & Auto-Reminder Scheduling

2.2: Classifies payer responses into:
     - Payment Commitment → pause reminders
     - Disputed Issue     → create task
     - No Response        → escalate, update defaulter flag

2.3: Schedules next reminder action based on aging and response history.
"""

import json
import requests
import pandas as pd
from datetime import date, timedelta
from enum import Enum
from config import MODEL, OLLAMA_URL
from reminder_strategy import build_strategy_context

# OLLAMA_URL = "http://localhost:11434/api/chat"
# MODEL      = "llama3.2"


# ── Response categories ───────────────────────────────────────────────────────
class ResponseCategory(str, Enum):
    PAYMENT_COMMITMENT = "Payment Commitment"
    DISPUTED_ISSUE     = "Disputed Issue"
    NO_RESPONSE        = "No Response"
    PARTIAL_OFFER      = "Partial Payment Offer"
    UNKNOWN            = "Unknown"


# ── 2.2 Response Classification ───────────────────────────────────────────────
CLASSIFICATION_SYSTEM = """You are a revenue collection triage AI for a hospital.
Classify the payer's response into exactly one of these categories:
- Payment Commitment: they confirm they will pay (full or timeline given)
- Partial Payment Offer: they offer a partial payment or installment
- Disputed Issue: they raise a problem (missing documents, billing error, claim rejection)
- No Response: the message is empty, automated, or clearly non-committal
- Unknown: genuinely ambiguous

Respond ONLY with a JSON object:
{
  "category": "<one of the 5 above>",
  "confidence": <0.0-1.0>,
  "summary": "<one sentence explaining the classification>",
  "action_required": "<what the finance team should do next>"
}"""


def classify_response(invoice_id: str, payer_response: str) -> dict:
    """
    Classifies a payer's response text and returns triage result.
    """
    if not payer_response or payer_response.strip() == "":
        return {
            "category":        ResponseCategory.NO_RESPONSE,
            "confidence":      1.0,
            "summary":         "No response received.",
            "action_required": "Escalate. Update defaulter flag. Schedule field visit if 50+ days.",
        }

    payload = {
        "model":    MODEL,
        "stream":   False,
        "messages": [
            {"role": "system", "content": CLASSIFICATION_SYSTEM},
            {
                "role": "user",
                "content": f"Invoice: {invoice_id}\nPayer response: \"{payer_response}\""
            }],
    }

    # Changed from Claude API to Ollama chat API; prompts/business logic stay the same.
    response = requests.post(
        OLLAMA_URL,
        json=payload,
        headers={"content-type": "application/json"},
        timeout=60,
    )
    response.raise_for_status()
    raw = response.json()["message"]["content"].strip()

    try:
        raw_clean = raw.replace("```json", "").replace("```", "").strip()
        result = json.loads(raw_clean)
        result["category"] = ResponseCategory(result.get("category", "Unknown"))
        return result
    except Exception:
        return {
            "category":        ResponseCategory.UNKNOWN,
            "confidence":      0.5,
            "summary":         raw,
            "action_required": "Manual review required.",
        }


# ── Triage actions ────────────────────────────────────────────────────────────
def triage_action(classification: dict, aging_days: int) -> dict:
    """
    Maps classification to concrete workflow actions.
    """
    cat = classification["category"]

    if cat == ResponseCategory.PAYMENT_COMMITMENT:
        return {
            "reminder_status": "Paused",
            "next_action":     "Monitor. Resume if payment not received in 3 days.",
            "create_task":     False,
            "escalate":        False,
        }
    elif cat == ResponseCategory.PARTIAL_OFFER:
        return {
            "reminder_status": "Paused",
            "next_action":     "Create task to review partial payment offer with finance head.",
            "create_task":     True,
            "task_type":       "Partial Payment Review",
            "escalate":        False,
        }
    elif cat == ResponseCategory.DISPUTED_ISSUE:
        return {
            "reminder_status": "Paused",
            "next_action":     "Create task to resolve dispute (documents/billing). Resume after closure.",
            "create_task":     True,
            "task_type":       "Dispute Resolution",
            "escalate":        False,
        }
    elif cat == ResponseCategory.NO_RESPONSE:
        return {
            "reminder_status": "Escalated",
            "next_action":     "Escalate defaulter flag. " + (
                "Assign field visit." if aging_days >= 50
                else "Send next channel reminder."
            ),
            "create_task":     aging_days >= 50,
            "task_type":       "Field Visit" if aging_days >= 50 else None,
            "escalate":        True,
        }
    else:
        return {
            "reminder_status": "Manual Review",
            "next_action":     "Assign to senior team member for manual review.",
            "create_task":     True,
            "task_type":       "Manual Review",
            "escalate":        False,
        }


# ── 2.3 Auto-Reminder Scheduling ─────────────────────────────────────────────
def schedule_next_reminder(aging_days: int,
                            reminders_sent: int,
                            last_reminder_date: date | None,
                            outstanding: float,
                            risk_label: str = "",
                            risk_score: float | None = None,
                            defaulter_flag: bool | None = None,
                            reminder_paused: bool = False) -> dict:
    """
    Determines whether a reminder should be sent today and on which channel.
    """
    strategy = build_strategy_context(
        outstanding=outstanding,
        aging_days=aging_days,
        risk_label=risk_label,
        risk_score=risk_score,
        defaulter_flag=defaulter_flag,
        reminders_sent=reminders_sent,
    )

    if reminder_paused:
        return {
            "send_today": False,
            "channel": "N/A",
            "next_scheduled_date": "N/A",
            "reason": "Reminders paused (payment commitment or dispute open).",
            "next_action": "Hold follow-up until finance review completes.",
            "manual_follow_up_required": False,
            "reminders_sent_so_far": reminders_sent,
        }

    today = date.today()
    wait_days = int(strategy["outreach_wait_days"])
    channel = str(strategy["next_channel"])
    manual_follow_up_required = channel not in strategy["automated_channels"]

    if strategy["escalation_required"]:
        return {
            "send_today": False,
            "channel": channel,
            "next_scheduled_date": today.isoformat(),
            "reason": (
                f"Escalate at {strategy['escalation_threshold_days']} days for the "
                f"{strategy['reminder_strategy']} tier."
            ),
            "next_action": str(strategy["next_action"]),
            "manual_follow_up_required": True,
            "reminders_sent_so_far": reminders_sent,
        }

    if strategy["reminder_limit_reached"]:
        return {
            "send_today": False,
            "channel": "Escalation Review",
            "next_scheduled_date": today.isoformat(),
            "reason": (
                f"Maximum of {strategy['max_reminders']} reminders reached for this amount tier."
            ),
            "next_action": "Move the invoice to escalation review.",
            "manual_follow_up_required": True,
            "reminders_sent_so_far": reminders_sent,
        }

    if last_reminder_date is None:
        due_by_cadence = True
        reason = "First follow-up in the amount-tier playbook."
    elif (today - last_reminder_date).days >= wait_days:
        due_by_cadence = True
        reason = f"Waiting period of {wait_days} days elapsed."
    else:
        due_by_cadence = False
        days_left = wait_days - (today - last_reminder_date).days
        reason = f"Next follow-up due in {days_left} day(s)."

    send_today = due_by_cadence and not manual_follow_up_required
    next_date = today if due_by_cadence else last_reminder_date + timedelta(days=wait_days)

    if manual_follow_up_required and due_by_cadence:
        reason = f"Next playbook step is a manual {channel.lower()}."

    return {
        "send_today": send_today,
        "channel": channel,
        "next_scheduled_date": next_date.isoformat(),
        "reason": reason,
        "next_action": str(strategy["next_action"]),
        "manual_follow_up_required": manual_follow_up_required and due_by_cadence,
        "reminders_sent_so_far": reminders_sent,
    }


# ── Quick demo ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # --- Response classification examples ---
    test_responses = [
        ("FB2026-1001", "We will transfer the payment by end of this week."),
        ("FB2026-1005", "Your claim is missing the discharge summary, please resubmit."),
        ("FB2026-1010", ""),   # No response
        ("FB2026-1015", "We can pay 50% now and the rest next month."),
    ]

    print("=== RESPONSE CLASSIFICATION ===\n")
    for inv_id, response in test_responses:
        print(f"Invoice: {inv_id}")
        print(f"Response: '{response or '<empty>'}'")
        classification = classify_response(inv_id, response)
        action         = triage_action(classification, aging_days=45)
        print(f"Category:   {classification['category']}")
        print(f"Summary:    {classification['summary']}")
        print(f"Triage:     {action['next_action']}")
        print(f"Task?       {'Yes – ' + action.get('task_type','') if action['create_task'] else 'No'}")
        print()

    # --- Scheduling examples ---
    print("=== REMINDER SCHEDULING ===\n")
    scenarios = [
        (15,  0, None,                                          False),
        (35,  1, date.today() - timedelta(days=8),             False),
        (48,  2, date.today() - timedelta(days=11),            False),
        (55,  3, date.today() - timedelta(days=5),             True),   # paused
    ]
    for aging, sent, last, paused in scenarios:
        sched = schedule_next_reminder(
            aging,
            sent,
            last,
            outstanding=42_000,
            risk_label="Chronic Delayer",
            reminder_paused=paused,
        )
        print(f"Aging: {aging}d | Reminders sent: {sent} | Paused: {paused}")
        print(f"  → Send today? {sched['send_today']} | Channel: {sched['channel']}")
        print(f"  → {sched['reason']}\n")
