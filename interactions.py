"""
Interaction logging for reminder and payer response history.

Public API:
    init_interactions_db() -> None
    log_reminder_sent(...) -> str
    log_response_received(...) -> str
    get_interactions_by_invoice(invoice_id) -> list[dict]
    get_last_reminder_date(invoice_id) -> date | None
    get_reminder_count(invoice_id) -> int
"""

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date


DB_PATH = "revenue_poc.db"


@contextmanager
def _get_conn():
    """Matches the sqlite3 connection pattern used in task_management.py."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _new_interaction_id() -> str:
    return "I-" + str(uuid.uuid4())[:8].upper()


def init_interactions_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interactions (
                interaction_id    TEXT PRIMARY KEY,
                invoice_id        TEXT NOT NULL,
                account_name      TEXT NOT NULL,
                interaction_type  TEXT NOT NULL CHECK (
                    interaction_type IN ('reminder_sent', 'response_received', 'escalation')
                ),
                channel           TEXT,
                direction         TEXT CHECK (direction IN ('outbound', 'inbound')),
                content           TEXT,
                ai_classification TEXT,
                created_date      TEXT NOT NULL
            )
            """
        )


def log_reminder_sent(
    invoice_id: str,
    account_name: str,
    channel: str,
    message_text: str,
) -> str:
    init_interactions_db()
    interaction_id = _new_interaction_id()

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO interactions (
                interaction_id, invoice_id, account_name, interaction_type,
                channel, direction, content, ai_classification, created_date
            )
            VALUES (?, ?, ?, 'reminder_sent', ?, 'outbound', ?, NULL, ?)
            """,
            (interaction_id, invoice_id, account_name, channel, message_text, date.today().isoformat()),
        )

    return interaction_id


def log_response_received(
    invoice_id: str,
    account_name: str,
    channel: str,
    response_text: str,
    ai_classification: str,
) -> str:
    init_interactions_db()
    interaction_id = _new_interaction_id()

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO interactions (
                interaction_id, invoice_id, account_name, interaction_type,
                channel, direction, content, ai_classification, created_date
            )
            VALUES (?, ?, ?, 'response_received', ?, 'inbound', ?, ?, ?)
            """,
            (
                interaction_id,
                invoice_id,
                account_name,
                channel,
                response_text,
                ai_classification,
                date.today().isoformat(),
            ),
        )

    return interaction_id


def get_interactions_by_invoice(invoice_id: str) -> list[dict]:
    init_interactions_db()
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT interaction_id, invoice_id, account_name, interaction_type,
                   channel, direction, content, ai_classification, created_date
            FROM interactions
            WHERE invoice_id = ?
            ORDER BY created_date DESC, rowid DESC
            """,
            (invoice_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_last_reminder_date(invoice_id: str) -> date | None:
    init_interactions_db()
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT created_date
            FROM interactions
            WHERE invoice_id = ? AND interaction_type = 'reminder_sent'
            ORDER BY created_date DESC, rowid DESC
            LIMIT 1
            """,
            (invoice_id,),
        ).fetchone()

    if row is None or not row["created_date"]:
        return None
    return date.fromisoformat(row["created_date"])


def get_reminder_count(invoice_id: str) -> int:
    init_interactions_db()
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS reminder_count
            FROM interactions
            WHERE invoice_id = ? AND interaction_type = 'reminder_sent'
            """,
            (invoice_id,),
        ).fetchone()
    return int(row["reminder_count"])


if __name__ == "__main__":
    # Demo added to verify the new interactions table and logging workflow end to end.
    demo_invoice_id = "INV-DEMO-001"
    demo_account = "Demo Hospital Account"

    init_interactions_db()
    reminder_id = log_reminder_sent(
        demo_invoice_id,
        demo_account,
        "SMS",
        "Reminder: payment is due for invoice INV-DEMO-001.",
    )
    response_id = log_response_received(
        demo_invoice_id,
        demo_account,
        "WhatsApp",
        "We will clear this by Friday.",
        "Payment Commitment",
    )

    print(f"Reminder logged: {reminder_id}")
    print(f"Response logged: {response_id}")
    print("Interactions:")
    for interaction in get_interactions_by_invoice(demo_invoice_id):
        print(interaction)
