"""
T1 – Database Setup & Excel Seeder
===================================
Run this ONCE to seed the configured SQLite database from the configured sample workbook.
After seeding, the Excel file is no longer needed — all reads/writes
go through SQLite.

Usage:
    python db_setup.py                          # seeds from default Excel
    python db_setup.py --data path/to/file.xlsx # seeds from custom path
    python db_setup.py --reset                  # drops & re-creates all tables
"""

import argparse
import sqlite3
import pandas as pd
from contextlib import contextmanager
from datetime import date
from config import DB_PATH, FALLBACK_XLSX

DEFAULT_XLSX     = FALLBACK_XLSX
CURRENT_SHEET    = "Apex Care Multispeciality"
HISTORICAL_SHEET = "Historical data"


# ── Connection helper ─────────────────────────────────────────────────────────

@contextmanager
def get_conn(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Schema ────────────────────────────────────────────────────────────────────

SCHEMA = """
-- Current outstanding invoices (replaces Apex Care Multispeciality sheet)
CREATE TABLE IF NOT EXISTS invoices (
    invoice_id       TEXT PRIMARY KEY,
    payer_category   TEXT NOT NULL,
    account_name     TEXT NOT NULL,
    patient_name     TEXT,
    location         TEXT,
    invoice_date     TEXT NOT NULL,
    due_date         TEXT NOT NULL,
    invoice_amount   REAL NOT NULL,
    amount_paid      REAL NOT NULL DEFAULT 0,
    payment_status   TEXT NOT NULL DEFAULT 'Unpaid',
    payment_date     TEXT,
    incentive_approved INTEGER NOT NULL DEFAULT 0,
    approved_discount_pct REAL NOT NULL DEFAULT 0,
    approved_discount_amount REAL NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL DEFAULT (date('now')),
    updated_at       TEXT NOT NULL DEFAULT (date('now'))
);

-- Historical payment records (replaces Historical data sheet)
CREATE TABLE IF NOT EXISTS payer_history (
    record_id        TEXT PRIMARY KEY,
    payer_category   TEXT NOT NULL,
    account_name     TEXT NOT NULL,
    patient_name     TEXT,
    invoice_number   TEXT,
    location         TEXT,
    invoice_date     TEXT,
    due_date         TEXT,
    invoice_amount   REAL NOT NULL,
    amount_paid      REAL NOT NULL DEFAULT 0,
    payment_status   TEXT,
    payment_date     TEXT,
    final_status     TEXT
);

-- Tasks (already in task_management.py — recreated here for consistency)
CREATE TABLE IF NOT EXISTS tasks (
    task_id          TEXT PRIMARY KEY,
    invoice_id       TEXT NOT NULL,
    account_name     TEXT NOT NULL,
    task_type        TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'Open',
    assigned_to      TEXT DEFAULT 'Unassigned',
    created_date     TEXT NOT NULL,
    due_date         TEXT,
    audit_log        TEXT NOT NULL DEFAULT '',
    escalation_flag  INTEGER NOT NULL DEFAULT 0
);

-- Field visit logs
CREATE TABLE IF NOT EXISTS field_visit_log (
    visit_id             TEXT PRIMARY KEY,
    task_id              TEXT NOT NULL,
    visit_date           TEXT NOT NULL,
    representative_name  TEXT NOT NULL,
    outcome              TEXT NOT NULL,
    follow_up_action     TEXT DEFAULT '',
    FOREIGN KEY (task_id) REFERENCES tasks(task_id)
);

-- Prompt Payer Rewards Program
CREATE TABLE IF NOT EXISTS payer_rewards (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  account_name TEXT NOT NULL,
  total_invoices INTEGER DEFAULT 0,
  on_time_payments INTEGER DEFAULT 0,
  early_payments INTEGER DEFAULT 0,
  on_time_rate REAL DEFAULT 0.0,
  tier TEXT DEFAULT 'None',
  rebate_pct REAL DEFAULT 0.0,
  reward_label TEXT DEFAULT '',
  tier_updated_at TEXT,
  at_risk_of_downgrade INTEGER DEFAULT 0
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_payer_rewards_account_name
ON payer_rewards(account_name);

CREATE TABLE IF NOT EXISTS insurer_rejection_patterns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  insurer_name TEXT NOT NULL,
  pattern TEXT NOT NULL,
  occurrence_count INTEGER DEFAULT 1,
  created_at TEXT,
  last_seen_at TEXT,
  UNIQUE(insurer_name, pattern)
);
"""


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    migrate_invoice_approval_columns(conn)
    migrate_invoice_reward_columns(conn)


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(row["name"] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def migrate_invoice_approval_columns(conn: sqlite3.Connection) -> None:
    columns = {
        "incentive_approved": "INTEGER NOT NULL DEFAULT 0",
        "approved_discount_pct": "REAL NOT NULL DEFAULT 0",
        "approved_discount_amount": "REAL NOT NULL DEFAULT 0",
    }
    for column, definition in columns.items():
        if not _column_exists(conn, "invoices", column):
            conn.execute(f"ALTER TABLE invoices ADD COLUMN {column} {definition}")


def _safe_add_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {definition}")
    except sqlite3.OperationalError:
        if not _column_exists(conn, table, column):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def migrate_invoice_reward_columns(conn: sqlite3.Connection) -> None:
    columns = {
        "reward_rebate_pct": "REAL DEFAULT 0.0",
        "reward_tier": "TEXT DEFAULT ''",
    }
    for column, definition in columns.items():
        try:
            _safe_add_column(conn, "invoices", column, definition)
        except Exception as exc:
            print(f"  Skipped reward migration for {column}: {exc}")


def drop_all_tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        DROP TABLE IF EXISTS field_visit_log;
        DROP TABLE IF EXISTS tasks;
        DROP TABLE IF EXISTS payer_rewards;
        DROP TABLE IF EXISTS insurer_rejection_patterns;
        DROP TABLE IF EXISTS payer_history;
        DROP TABLE IF EXISTS invoices;
    """)


# ── Seeding helpers ───────────────────────────────────────────────────────────

def _safe_date(val) -> str | None:
    """Convert pandas Timestamp / NaT / None to ISO date string or None."""
    if val is None or (hasattr(val, 'isnull') and val is pd.NaT):
        return None
    try:
        return pd.Timestamp(val).date().isoformat()
    except Exception:
        return None


def seed_invoices(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Insert current invoice rows. Skips duplicates by invoice_id."""
    inserted = 0
    for _, row in df.iterrows():
        try:
            conn.execute("""
                INSERT OR IGNORE INTO invoices
                  (invoice_id, payer_category, account_name, patient_name,
                   location, invoice_date, due_date, invoice_amount,
                   amount_paid, payment_status, payment_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                str(row.get("Invoice_Number", "")).strip(),
                str(row.get("Payer_Category", "")).strip().upper(),
                str(row.get("Account_Name",   "")).strip(),
                str(row.get("Patient_Name",   "")).strip(),
                str(row.get("Hospital_Location", "")).strip(),
                _safe_date(row.get("Invoice_Date")),
                _safe_date(row.get("Due_Date")),
                float(row.get("Invoice_Amount", 0) or 0),
                float(row.get("Amount_Paid",    0) or 0),
                str(row.get("Payment_Status",  "Unpaid")).strip(),
                _safe_date(row.get("Payment_Date")),
            ))
            inserted += conn.execute("SELECT changes()").fetchone()[0]
        except Exception as e:
            print(f"  ⚠ Skipped invoice row: {e}")
    return inserted


def seed_payer_history(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Insert historical rows. record_id is derived from Invoice_Number."""
    inserted = 0
    for _, row in df.iterrows():
        inv_num = str(row.get("Invoice_Number", "")).strip()
        try:
            conn.execute("""
                INSERT OR IGNORE INTO payer_history
                  (record_id, payer_category, account_name, patient_name,
                   invoice_number, location, invoice_date, due_date,
                   invoice_amount, amount_paid, payment_status,
                   payment_date, final_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                inv_num,
                str(row.get("Payer_Category",    "")).strip().upper(),
                str(row.get("Account_Name",      "")).strip(),
                str(row.get("Patient_Name",      "")).strip(),
                inv_num,
                str(row.get("Hospital_Location", "")).strip(),
                _safe_date(row.get("Invoice_Date")),
                _safe_date(row.get("Due_Date")),
                float(row.get("Invoice_Amount",  0) or 0),
                float(row.get("Amount_Paid",     0) or 0),
                str(row.get("Payment_Status",    "")).strip(),
                _safe_date(row.get("Payment_Date")),
                str(row.get("Final_Status",      "")).strip(),
            ))
            inserted += conn.execute("SELECT changes()").fetchone()[0]
        except Exception as e:
            print(f"  ⚠ Skipped history row: {e}")
    return inserted


# ── Main seeder ───────────────────────────────────────────────────────────────

def seed_from_excel(xlsx_path: str = DEFAULT_XLSX,
                    reset: bool = False) -> None:
    print(f"\n{'='*60}")
    print(f"  DATABASE SETUP – {DB_PATH}")
    print(f"{'='*60}")

    print(f"\n  Reading Excel: {xlsx_path}")
    df_current    = pd.read_excel(xlsx_path, sheet_name=CURRENT_SHEET)
    df_historical = pd.read_excel(xlsx_path, sheet_name=HISTORICAL_SHEET)
    print(f"  Current rows    : {len(df_current)}")
    print(f"  Historical rows : {len(df_historical)}")

    with get_conn() as conn:
        if reset:
            print("\n  [RESET] Dropping all tables...")
            drop_all_tables(conn)

        print("\n  Creating schema...")
        create_schema(conn)

        print("\n  Seeding invoices...")
        n_inv = seed_invoices(conn, df_current)
        print(f"  Inserted: {n_inv} invoices")

        print("\n  Seeding payer history...")
        n_hist = seed_payer_history(conn, df_historical)
        print(f"  Inserted: {n_hist} history records")

    # Verify
    with get_conn() as conn:
        counts = {
            tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in ("invoices", "payer_history", "tasks", "field_visit_log")
        }

    print(f"\n  {'Table':<20} {'Rows':>6}")
    print(f"  {'-'*28}")
    for tbl, cnt in counts.items():
        print(f"  {tbl:<20} {cnt:>6}")

    print(f"\n✅  Database ready: {DB_PATH}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",  default=DEFAULT_XLSX,
                        help="Path to source Excel file")
    parser.add_argument("--reset", action="store_true",
                        help="Drop and recreate all tables before seeding")
    args = parser.parse_args()
    seed_from_excel(xlsx_path=args.data, reset=args.reset)
