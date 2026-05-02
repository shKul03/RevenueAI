"""
T3 – Data Ingestor (SQLite-backed)
====================================
Reads current invoices and payer history from the configured SQLite database.
Excel is no longer read at runtime — it was used once by db_setup.py to seed.

Falls back to Excel if the DB is missing or empty, so the pipeline
still works on a fresh clone before db_setup.py has been run.

Public API (unchanged from original):
    load_data(source=None) → (current_df, historical_df)
"""

import sqlite3
import os
import pandas as pd
from contextlib import contextmanager
from datetime import date
from config import DB_PATH, FALLBACK_XLSX

CURRENT_SHEET    = "Apex Care Multispeciality"
HISTORICAL_SHEET = "Historical data"


# ── Connection ────────────────────────────────────────────────────────────────

@contextmanager
def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


# ── SQLite readers ────────────────────────────────────────────────────────────

def _load_from_db() -> tuple[pd.DataFrame, pd.DataFrame]:
    with _get_conn() as conn:
        invoice_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(invoices)").fetchall()
        }
        incentive_approved_select = (
            "COALESCE(incentive_approved, 0)"
            if "incentive_approved" in invoice_columns
            else "0"
        )
        approved_pct_select = (
            "COALESCE(approved_discount_pct, 0)"
            if "approved_discount_pct" in invoice_columns
            else "0"
        )
        approved_amount_select = (
            "COALESCE(approved_discount_amount, 0)"
            if "approved_discount_amount" in invoice_columns
            else "0"
        )
        reward_rebate_pct_select = (
            "COALESCE(reward_rebate_pct, 0)"
            if "reward_rebate_pct" in invoice_columns
            else "0"
        )
        reward_tier_select = (
            "COALESCE(reward_tier, '')"
            if "reward_tier" in invoice_columns
            else "''"
        )

        current = pd.read_sql_query(f"""
            SELECT
                invoice_id       AS invoice_id,
                payer_category,
                account_name,
                patient_name,
                location,
                invoice_date,
                due_date,
                invoice_amount,
                amount_paid,
                payment_status,
                payment_date,
                {incentive_approved_select} AS incentive_approved,
                {approved_pct_select} AS approved_discount_pct,
                {approved_amount_select} AS approved_discount_amount,
                {reward_rebate_pct_select} AS reward_rebate_pct,
                {reward_tier_select} AS reward_tier
            FROM invoices
        """, conn)

        historical = pd.read_sql_query("""
            SELECT
                record_id        AS invoice_id,
                payer_category,
                account_name,
                patient_name,
                location,
                invoice_date,
                due_date,
                invoice_amount,
                amount_paid,
                payment_status,
                payment_date,
                final_status
            FROM payer_history
        """, conn)

    return current, historical


# ── Excel fallback readers ────────────────────────────────────────────────────

EXCEL_CURRENT_MAP = {
    "Invoice_Number":   "invoice_id",
    "Payer_Category":   "payer_category",
    "Account_Name":     "account_name",
    "Patient_Name":     "patient_name",
    "Hospital_Location":"location",
    "Invoice_Date":     "invoice_date",
    "Due_Date":         "due_date",
    "Invoice_Amount":   "invoice_amount",
    "Amount_Paid":      "amount_paid",
    "Payment_Status":   "payment_status",
    "Payment_Date":     "payment_date",
}

EXCEL_HIST_MAP = {
    **EXCEL_CURRENT_MAP,
    "Final_Status": "final_status",
}


def _load_from_excel(xlsx_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_c = pd.read_excel(xlsx_path, sheet_name=CURRENT_SHEET)
    raw_h = pd.read_excel(xlsx_path, sheet_name=HISTORICAL_SHEET)
    current    = raw_c.rename(columns=EXCEL_CURRENT_MAP)
    historical = raw_h.rename(columns=EXCEL_HIST_MAP)
    return current, historical


# ── Standardisation (shared) ──────────────────────────────────────────────────

def _standardize(df: pd.DataFrame, is_historical: bool) -> pd.DataFrame:
    df = df.copy()

    for col in ["invoice_date", "due_date", "payment_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in ["invoice_amount", "amount_paid"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["outstanding"] = df["invoice_amount"] - df["amount_paid"]

    df["payer_category"] = df["payer_category"].astype(str).str.strip().str.upper()

    today = pd.Timestamp(date.today())
    if not is_historical:
        df["aging_days"] = (today - df["due_date"]).dt.days.clip(lower=0)
    else:
        df["days_late"] = (df["payment_date"] - df["due_date"]).dt.days

    return df


# ── Public API ────────────────────────────────────────────────────────────────

def load_data(source: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (current_df, historical_df) standardised to internal schema.

    source:
        None        → auto: SQLite if available, else Excel fallback
        "db"        → force SQLite
        "excel"     → force Excel (uses FALLBACK_XLSX)
        "path/to/x" → force a specific Excel file
    """
    use_db = False

    if source is None:
        # Auto: use DB if it exists and has rows
        if os.path.exists(DB_PATH):
            with _get_conn() as conn:
                count = conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
            use_db = count > 0
        # else fall through to Excel
    elif source == "db":
        use_db = True
    elif source == "excel":
        use_db = False
    else:
        # Treat as a path to a specific Excel file
        return (
            _standardize(raw, is_historical=(i == 1))
            for i, raw in enumerate(_load_from_excel(source))
        )

    if use_db:
        raw_current, raw_historical = _load_from_db()
    else:
        xlsx = FALLBACK_XLSX
        print(f"  [data_ingestor] DB not found or empty — falling back to {xlsx}")
        raw_current, raw_historical = _load_from_excel(xlsx)

    current    = _standardize(raw_current,    is_historical=False)
    historical = _standardize(raw_historical, is_historical=True)

    return current, historical


# ── Invoice write-back (for finance user updates) ─────────────────────────────

def update_invoice_payment(invoice_id: str,
                            amount_paid: float,
                            payment_status: str,
                            payment_date: str | None = None) -> bool:
    """
    Updates payment info for an invoice in the DB.
    Called by the dashboard when a finance user records a payment.
    Returns False if invoice_id not found.
    """
    if not os.path.exists(DB_PATH):
        return False

    today = date.today().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        cursor = conn.execute("""
            UPDATE invoices
               SET amount_paid     = ?,
                   payment_status  = ?,
                   payment_date    = ?,
                   updated_at      = ?
             WHERE invoice_id      = ?
        """, (amount_paid, payment_status,
              payment_date or today, today, invoice_id))
        conn.commit()
        return cursor.rowcount > 0


def add_new_invoice(invoice_id: str,
                    payer_category: str,
                    account_name: str,
                    patient_name: str,
                    location: str,
                    invoice_date: str,
                    due_date: str,
                    invoice_amount: float) -> bool:
    """
    Inserts a new invoice into the DB.
    Called by the dashboard when a finance user adds a new account/invoice.
    Returns False if invoice_id already exists.
    """
    if not os.path.exists(DB_PATH):
        return False

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        cursor = conn.execute("""
            INSERT OR IGNORE INTO invoices
              (invoice_id, payer_category, account_name, patient_name,
               location, invoice_date, due_date, invoice_amount,
               amount_paid, payment_status)
            VALUES (?,?,?,?,?,?,?,?,0,'Unpaid')
        """, (invoice_id, payer_category.strip().upper(), account_name,
              patient_name, location, invoice_date, due_date, invoice_amount))
        conn.commit()
        return cursor.rowcount > 0


if __name__ == "__main__":
    current, historical = load_data()
    print(f"Loaded {len(current)} current invoices and {len(historical)} history records.")
    print(f"\nCurrent sample:")
    print(current[["invoice_id", "account_name", "invoice_amount",
                    "outstanding", "aging_days"]].head(5).to_string(index=False))
    print(f"\nHistorical sample:")
    print(historical[["invoice_id", "account_name", "final_status",
                       "days_late"]].head(5).to_string(index=False))
