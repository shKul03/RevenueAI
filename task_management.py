"""
Task 3 – Task & Case Management
Persists tasks and field-visit logs to SQLite (revenue_poc.db).

Tables
------
tasks           : one row per task, append-only audit log, escalation flag
field_visit_log : one row per field visit linked to a task

Public API
----------
init_db()                                → ensure schema exists
create_task(...)                         → str (task_id)
update_task_status(task_id, status, ...) → bool
add_audit_note(task_id, note)            → bool
log_field_visit(task_id, ...)            → str (visit_id)
get_open_tasks()                         → list[dict]
get_tasks_by_invoice(invoice_id)         → list[dict]
create_tasks_from_triage(...)            → str | None
check_and_escalate_open_tasks(queue_df)  → int (count escalated)
"""

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, timedelta

import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH                    = "revenue_poc.db"
DEFAULT_DUE_DAYS           = 7   # days until task is due when not specified
ESCALATION_AGING_THRESHOLD = 50  # aging_days threshold for auto-escalation

# ── Internal helpers ──────────────────────────────────────────────────────────

@contextmanager
def _get_conn():
    """Context manager: commit on success, rollback on error, always close."""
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


def _append_audit(existing_log: str, note: str) -> str:
    """Appends a timestamped entry to an audit log string."""
    timestamp = date.today().isoformat()
    entry     = f"[{timestamp}] {note}"
    return (existing_log + "\n" + entry).strip()


def _new_task_id() -> str:
    return "T-" + str(uuid.uuid4())[:8].upper()


def _new_visit_id() -> str:
    return "V-" + str(uuid.uuid4())[:6].upper()


# ── Schema creation ───────────────────────────────────────────────────────────

def init_db() -> None:
    """Create the tasks and field_visit_log tables if they do not yet exist."""
    with _get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id         TEXT PRIMARY KEY,
                invoice_id      TEXT NOT NULL,
                account_name    TEXT NOT NULL,
                task_type       TEXT NOT NULL,
                status          TEXT NOT NULL DEFAULT 'Open',
                assigned_to     TEXT          DEFAULT 'Unassigned',
                created_date    TEXT NOT NULL,
                due_date        TEXT,
                audit_log       TEXT NOT NULL DEFAULT '',
                escalation_flag INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS field_visit_log (
                visit_id            TEXT PRIMARY KEY,
                task_id             TEXT NOT NULL,
                visit_date          TEXT NOT NULL,
                representative_name TEXT NOT NULL,
                outcome             TEXT NOT NULL,
                follow_up_action    TEXT DEFAULT '',
                FOREIGN KEY (task_id) REFERENCES tasks(task_id)
            );
        """)


# ── Core task functions ───────────────────────────────────────────────────────

def create_task(
    invoice_id:   str,
    account_name: str,
    task_type:    str,
    assigned_to:  str = "Unassigned",
    due_date:     str | None = None,
    aging_days:   int = 0,
) -> str:
    """
    Creates a new task record and returns its task_id.

    Escalation flag is automatically set to 1 when aging_days >= 50
    and an audit note is appended recording the reason.
    """
    init_db()

    task_id   = _new_task_id()
    today_str = date.today().isoformat()
    due_str   = due_date or (date.today() + timedelta(days=DEFAULT_DUE_DAYS)).isoformat()
    escalate  = 1 if aging_days >= ESCALATION_AGING_THRESHOLD else 0

    initial_log = _append_audit(
        "",
        f"Task created. Type: {task_type}. Assigned to: {assigned_to}."
    )
    if escalate:
        initial_log = _append_audit(
            initial_log,
            f"AUTO-ESCALATED: invoice aging ({aging_days}d) >= {ESCALATION_AGING_THRESHOLD}d threshold."
        )

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO tasks
              (task_id, invoice_id, account_name, task_type, status,
               assigned_to, created_date, due_date, audit_log, escalation_flag)
            VALUES (?, ?, ?, ?, 'Open', ?, ?, ?, ?, ?)
            """,
            (task_id, invoice_id, account_name, task_type,
             assigned_to, today_str, due_str, initial_log, escalate)
        )
    return task_id


def update_task_status(task_id: str, new_status: str, note: str = "") -> bool:
    """
    Updates the status of an existing task.

    Allowed statuses: 'Open' | 'In Progress' | 'Closed'.
    Appends the status change (and optional note) to the audit log.
    Returns False if task_id does not exist.
    """
    valid_statuses = {"Open", "In Progress", "Closed"}
    if new_status not in valid_statuses:
        raise ValueError(
            f"Invalid status '{new_status}'. Must be one of {valid_statuses}."
        )

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT audit_log FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        if row is None:
            return False

        log_text = note if note else f"Status changed to '{new_status}'."
        new_log  = _append_audit(row["audit_log"], log_text)
        conn.execute(
            "UPDATE tasks SET status = ?, audit_log = ? WHERE task_id = ?",
            (new_status, new_log, task_id)
        )
    return True


def add_audit_note(task_id: str, note: str) -> bool:
    """
    Appends a free-text note to the task's audit log without changing its status.
    Returns False if task_id does not exist.
    """
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT audit_log FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        if row is None:
            return False
        new_log = _append_audit(row["audit_log"], note)
        conn.execute(
            "UPDATE tasks SET audit_log = ? WHERE task_id = ?",
            (new_log, task_id)
        )
    return True


def check_and_escalate_open_tasks(queue_df: pd.DataFrame | None = None) -> int:
    """
    Scans all Open tasks with escalation_flag = 0.
    Sets the flag and appends an audit note for any task whose invoice
    has aging_days >= 50 (matched from queue_df) or which has been
    open for >= 50 days (fallback).

    Returns the count of tasks newly escalated.
    """
    init_db()
    escalated = 0
    today     = date.today()

    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT task_id, invoice_id, created_date, audit_log
               FROM tasks
               WHERE status = 'Open' AND escalation_flag = 0"""
        ).fetchall()

        for row in rows:
            should_escalate = False

            # Primary: match aging from live queue data
            if queue_df is not None and not queue_df.empty:
                match = queue_df[queue_df["invoice_id"] == row["invoice_id"]]
                if not match.empty:
                    aging = int(match.iloc[0].get("aging_days", 0))
                    should_escalate = aging >= ESCALATION_AGING_THRESHOLD

            # Fallback: days since task was created
            if not should_escalate:
                created      = date.fromisoformat(row["created_date"])
                days_open    = (today - created).days
                should_escalate = days_open >= ESCALATION_AGING_THRESHOLD

            if should_escalate:
                new_log = _append_audit(
                    row["audit_log"],
                    "AUTO-ESCALATED: Open task exceeded escalation aging threshold."
                )
                conn.execute(
                    "UPDATE tasks SET escalation_flag = 1, audit_log = ? WHERE task_id = ?",
                    (new_log, row["task_id"])
                )
                escalated += 1

    return escalated


# ── Field visit functions ─────────────────────────────────────────────────────

def log_field_visit(
    task_id:             str,
    representative_name: str,
    outcome:             str,
    follow_up_action:    str = "",
    visit_date:          str | None = None,
) -> str:
    """
    Records a field visit against a task and returns the new visit_id.
    Also appends a note to the task's audit log.
    """
    init_db()
    visit_id  = _new_visit_id()
    vdate_str = visit_date or date.today().isoformat()

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO field_visit_log
              (visit_id, task_id, visit_date, representative_name, outcome, follow_up_action)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (visit_id, task_id, vdate_str, representative_name, outcome, follow_up_action)
        )
        # Mirror in task audit log
        row = conn.execute(
            "SELECT audit_log FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        if row is not None:
            note    = f"Field visit [{visit_id}] by {representative_name}. Outcome: {outcome}."
            new_log = _append_audit(row["audit_log"], note)
            conn.execute(
                "UPDATE tasks SET audit_log = ? WHERE task_id = ?",
                (new_log, task_id)
            )
    return visit_id


# ── Query functions ───────────────────────────────────────────────────────────

def get_open_tasks() -> list[dict]:
    """Returns all Open and In Progress tasks, escalated first, oldest first."""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT task_id, invoice_id, account_name, task_type, status,
                   assigned_to, created_date, due_date, audit_log, escalation_flag
            FROM tasks
            WHERE status IN ('Open', 'In Progress')
            ORDER BY escalation_flag DESC, created_date ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_tasks_by_invoice(invoice_id: str) -> list[dict]:
    """Returns all tasks (any status) for a given invoice_id, newest first."""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT task_id, invoice_id, account_name, task_type, status,
                   assigned_to, created_date, due_date, audit_log, escalation_flag
            FROM tasks
            WHERE invoice_id = ?
            ORDER BY created_date DESC
            """,
            (invoice_id,)
        ).fetchall()
    return [dict(r) for r in rows]


# ── Triage integration ────────────────────────────────────────────────────────

def create_tasks_from_triage(
    invoice_id:   str,
    account_name: str,
    triage_result: dict,
    aging_days:   int = 0,
) -> str | None:
    """
    Consumes the output of response_triage.triage_action().
    Creates a task only when create_task=True in the result.

    Returns the new task_id, or None if no task was needed.
    """
    if not triage_result.get("create_task", False):
        return None

    task_type   = triage_result.get("task_type") or "General Follow-up"
    next_action = triage_result.get("next_action", "")

    # Route to sensible default owners
    owner_map = {
        "Field Visit":            "Field Representative",
        "Dispute Resolution":     "Billing Team",
        "Partial Payment Review": "Finance Head",
        "Manual Review":          "Senior Finance Officer",
    }
    assigned_to = owner_map.get(task_type, "Finance Team")

    task_id = create_task(
        invoice_id=invoice_id,
        account_name=account_name,
        task_type=task_type,
        assigned_to=assigned_to,
        aging_days=aging_days,
    )

    if next_action:
        add_audit_note(task_id, f"Triage action: {next_action}")

    return task_id


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from datetime import date as _date

    print("=" * 60)
    print("  TASK MANAGEMENT – DEMO")
    print("=" * 60)

    # 1. Create sample tasks
    t1 = create_task("INV-1001", "Apollo Hospitals",   "Dispute Resolution",     "Billing Team",       aging_days=35)
    t2 = create_task("INV-1002", "HDFC Ergo Insurance","Field Visit",            "Field Representative", aging_days=55)
    t3 = create_task("INV-1003", "Star Health",        "Partial Payment Review", "Finance Head",       aging_days=20)

    print(f"\n✅  Created tasks: {t1}, {t2}, {t3}")

    # 2. Update statuses
    update_task_status(t1, "In Progress", "Billing team contacted payer for missing documents.")
    update_task_status(t3, "Closed",      "Partial payment of ₹45,000 accepted by Finance Head.")

    # 3. Add audit notes
    add_audit_note(t2, "Phone call attempted – no answer. Field visit scheduled for next week.")

    # 4. Log a field visit
    vid = log_field_visit(t2, "Rahul Sharma", "Payer present. Promised payment by Friday.",
                          "Follow up by email if payment not received by EOD Friday.")
    print(f"✅  Logged field visit: {vid}")

    # 5. Check escalations
    n = check_and_escalate_open_tasks()
    print(f"✅  Auto-escalated: {n} task(s)")

    # 6. Display open tasks
    print("\n── OPEN / IN-PROGRESS TASKS ──")
    tasks = get_open_tasks()
    hdr   = f"{'Task ID':<12} {'Invoice':<12} {'Account':<22} {'Type':<24} {'Status':<12} {'Assigned To':<22} {'Esc?'}"
    print(hdr)
    print("-" * len(hdr))
    for t in tasks:
        esc = "⚠ YES" if t["escalation_flag"] else "No"
        print(
            f"{t['task_id']:<12} {t['invoice_id']:<12} {t['account_name']:<22} "
            f"{t['task_type']:<24} {t['status']:<12} {t['assigned_to']:<22} {esc}"
        )

    # 7. Lookup by invoice
    print(f"\n── TASKS FOR INV-1002 ──")
    for t in get_tasks_by_invoice("INV-1002"):
        print(f"  {t['task_id']} | {t['status']} | {t['task_type']}")
        for line in t["audit_log"].split("\n"):
            print(f"    {line}")
