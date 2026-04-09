"""
Task 2.1 – AI Message Generation
Calls Claude API to generate contextual, polite reminder messages
for each invoice in the priority queue.
"""

import json
import requests
import pandas as pd
from config import OLLAMA_URL, MODEL

# OLLAMA_URL = "http://localhost:11434/api/chat"
# MODEL      = "llama3.2"

SYSTEM_PROMPT = """You are a professional revenue collection assistant for Apex Care Multispeciality Hospital.
Your job is to draft polite, empathetic, and firm payment reminder messages.
Always include: the invoice amount, days overdue, any applicable incentive or penalty, and a clear call to action.
Keep the tone professional yet understanding. Never be rude or threatening.
Respond ONLY with the message text – no subject line, no preamble."""


def generate_reminder_message(row: pd.Series, channel: str = "email") -> str:
    """
    Generates a reminder message for a single invoice row.
    channel: 'email' | 'sms' | 'whatsapp'
    """
    print(f"Generating {channel} message for invoice {row['invoice_id']} (Account: {row['account_name']}, Days Overdue: {row['aging_days']})")
    channel_instructions = {
        "email":    "Write a formal email body (3-4 short paragraphs).",
        "sms":      """Write a concise SMS under 60 characters. Your goal is to produce messages that are:
                        - Deliverable via SMS
                        - Compliant with Indian telecom (TRAI/DLT) and WhatsApp Business policies
                        - Non-spammy and non-triggering for fraud filters
                        - Professional, neutral, and polite

                    ---

                    ## ⚠️ HARD RULES (must follow)

                    1. No spam / promotional tone
                    - Do NOT use: "limited offer", "buy now", "urgent deal", "click immediately", "act fast"
                    - Do NOT exaggerate urgency or threaten penalties aggressively

                    2. No phishing / scam-like language
                    - Do NOT mention: "account suspended", "legal action", "police case", "final warning"
                    - Do NOT impersonate banks or government bodies

                    3. Keep tone neutral and professional
                    - Polite reminder only
                    - No emotional manipulation or fear tactics

                    4. No risky links
                    - If a link is included, it must be a clean HTTPS domain (no shortened URLs like bit.ly)

                    5. Must be suitable for India telecom filters
                    - Avoid ALL CAPS
                    - Avoid excessive punctuation (!!!)
                    - Avoid repetitive wording""",
        "whatsapp": "Write a friendly WhatsApp message with emojis, under 300 characters.",
    }

    user_prompt = f"""
Generate a {channel} payment reminder with these details:
- Hospital: Apex Care Multispeciality
- Payer / Account: {row['account_name']} ({row['payer_category']})
- Invoice Number: {row['invoice_id']}
- Invoice Amount: ₹{row['invoice_amount']:,.0f}
- Outstanding: ₹{row['outstanding']:,.0f}
- Days Overdue: {int(row['aging_days'])} days
- Financial Note: {row['financial_note']}
- Risk Profile: {row['risk_label']}

{channel_instructions.get(channel, channel_instructions['email'])}
"""

    payload = {
        "model":    MODEL,
        "stream":   False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}],
    }

    # Changed from Claude API to Ollama chat API; prompts/business logic stay the same.
    response = requests.post(
        OLLAMA_URL,
        json=payload,
        headers={"content-type": "application/json"},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return data["message"]["content"].strip()


def generate_messages_for_queue(queue: pd.DataFrame,
                                 top_n: int = 5) -> pd.DataFrame:
    """
    Generates messages for the top N entries in the queue.
    Adds 'ai_message' and 'channel_used' columns.
    """
    results = []
    for _, row in queue.head(top_n).iterrows():
        channel = _pick_channel(row["aging_days"])
        try:
            message = generate_reminder_message(row, channel)
        except Exception as e:
            message = f"[Error generating message: {e}]"
        results.append({
            "invoice_id":    row["invoice_id"],
            "account_name":  row["account_name"],
            "channel_used":  channel,
            "ai_message":    message,
        })
    return pd.DataFrame(results)


def _pick_channel(aging_days: int) -> str:
    if aging_days >= 50: return "email"       # Formal for escalations
    if aging_days >= 40: return "whatsapp"
    if aging_days >= 30: return "sms"
    return "sms"


if __name__ == "__main__":
    from data_ingestor import load_data
    from defaulter_scoring import build_payer_profiles, enrich_current_with_risk
    from penalty_incentive import apply_financials
    from queue_prioritiser import build_priority_queue

    current, historical = load_data("POC_Sample_Data.xlsx")
    profiles = build_payer_profiles(historical)
    enriched = enrich_current_with_risk(current, profiles)
    with_fin = apply_financials(enriched)
    queue    = build_priority_queue(with_fin)

    print("Generating AI messages for top 3 queue entries...\n")
    messages = generate_messages_for_queue(queue, top_n=3)

    for _, msg in messages.iterrows():
        print(f"{'='*60}")
        print(f"Invoice: {msg['invoice_id']} | Account: {msg['account_name']}")
        print(f"Channel: {msg['channel_used'].upper()}")
        print(f"\nMessage:\n{msg['ai_message']}\n")
