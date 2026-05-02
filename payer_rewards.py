from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta
from typing import Any

from config import DB_PATH


TIER_ORDER = {"Gold": 0, "Silver": 1, "Bronze": 2, "None": 3}

REWARDS_SCHEMA = """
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
"""


def _get_conn(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


# def _parse_date(value: Any) -> date | None:
#     if value is None:
#         return None

def _parse_date(value: Any) -> date | None:
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).date()
        except ValueError:
            continue

    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        return None


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(REWARDS_SCHEMA)
    for column, definition in {
        "reward_rebate_pct": "REAL DEFAULT 0.0",
        "reward_tier": "TEXT DEFAULT ''",
    }.items():
        try:
            _safe_add_column(conn, "invoices", column, definition)
        except Exception:
            pass

def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(row["name"] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone() is not None


def _safe_add_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {definition}")
    except sqlite3.OperationalError:
        if not _column_exists(conn, table, column):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


# def _ensure_schema(conn: sqlite3.Connection) -> None:
#     conn.executescript(REWARDS_SCHEMA)
#     for column, definition in {
#         "reward_rebate_pct": "REAL DEFAULT 0.0",
#         "reward_tier": "TEXT DEFAULT ''",
#     }.items():
#         try:
#             _safe_add_column(conn, "invoices", column, definition)
#         except Exception:
#             pass
#     text = str(value).strip()
#     if not text:
#         return None
#     for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
#         try:
#             return datetime.strptime(text[:19], fmt).date()
#         except ValueError:
#             continue
#     try:
#         return datetime.fromisoformat(text).date()
#     except ValueError:
#         return None


def _classify_tier(on_time_rate: float) -> tuple[str, float, str]:
    if on_time_rate >= 90:
        return "Gold", 1.0, "Trusted Partner"
    if on_time_rate >= 70:
        return "Silver", 0.5, "Preferred Payer"
    if on_time_rate >= 50:
        return "Bronze", 0.0, "Health Checkup Voucher Eligible"
    return "None", 0.0, ""


def _at_risk(on_time_rate: float, tier: str) -> int:
    boundary = {"Gold": 90, "Silver": 70, "Bronze": 50}.get(tier)
    if boundary is None:
        return 0
    return int(0 <= on_time_rate - boundary <= 5)


def _record(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["at_risk_of_downgrade"] = int(result.get("at_risk_of_downgrade") or 0)
    return result


def calculate_payer_rewards(db_path: str = DB_PATH) -> list[dict]:
    """
    Read all invoices with payment dates from the invoices table.
    Group by account_name.
    Calculate on_time_rate, tier, rebate_pct, reward_label, at_risk_of_downgrade.
    Upsert results into payer_rewards table.
    Return list of reward records.
    """
    with _get_conn(db_path) as conn:
        _ensure_schema(conn)
        if not _table_exists(conn, "invoices"):
            return []
        rows = conn.execute(
            """
            SELECT account_name, due_date, payment_date
            FROM invoices
            WHERE payment_date IS NOT NULL
              AND TRIM(payment_date) <> ''
              AND account_name IS NOT NULL
              AND TRIM(account_name) <> ''
            """
        ).fetchall()

        by_account: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            by_account.setdefault(str(row["account_name"]), []).append(row)

        calculated: list[dict[str, Any]] = []
        updated_at = datetime.utcnow().isoformat(timespec="seconds")

        for account_name, account_rows in by_account.items():
            total_invoices = 0
            on_time_payments = 0
            early_payments = 0

            for row in account_rows:
                due_date = _parse_date(row["due_date"])
                payment_date = _parse_date(row["payment_date"])
                if due_date is None or payment_date is None:
                    continue

                total_invoices += 1
                if payment_date <= due_date:
                    on_time_payments += 1
                if payment_date <= due_date - timedelta(days=5):
                    early_payments += 1

            if total_invoices == 0:
                continue

            on_time_rate = round((on_time_payments / total_invoices) * 100, 2)
            tier, rebate_pct, reward_label = _classify_tier(on_time_rate)
            at_risk = _at_risk(on_time_rate, tier)

            conn.execute(
                """
                INSERT INTO payer_rewards (
                    account_name,
                    total_invoices,
                    on_time_payments,
                    early_payments,
                    on_time_rate,
                    tier,
                    rebate_pct,
                    reward_label,
                    tier_updated_at,
                    at_risk_of_downgrade
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_name) DO UPDATE SET
                    total_invoices = excluded.total_invoices,
                    on_time_payments = excluded.on_time_payments,
                    early_payments = excluded.early_payments,
                    on_time_rate = excluded.on_time_rate,
                    tier = excluded.tier,
                    rebate_pct = excluded.rebate_pct,
                    reward_label = excluded.reward_label,
                    tier_updated_at = excluded.tier_updated_at,
                    at_risk_of_downgrade = excluded.at_risk_of_downgrade
                """,
                (
                    account_name,
                    total_invoices,
                    on_time_payments,
                    early_payments,
                    on_time_rate,
                    tier,
                    rebate_pct,
                    reward_label,
                    updated_at,
                    at_risk,
                ),
            )
            conn.execute(
                """
                UPDATE invoices
                   SET reward_rebate_pct = ?,
                       reward_tier = ?,
                       updated_at = date('now')
                 WHERE account_name = ?
                """,
                (rebate_pct if tier in {"Gold", "Silver"} else 0.0, tier, account_name),
            )
            calculated.append(
                {
                    "account_name": account_name,
                    "total_invoices": total_invoices,
                    "on_time_payments": on_time_payments,
                    "early_payments": early_payments,
                    "on_time_rate": on_time_rate,
                    "tier": tier,
                    "rebate_pct": rebate_pct,
                    "reward_label": reward_label,
                    "tier_updated_at": updated_at,
                    "at_risk_of_downgrade": at_risk,
                }
            )

        conn.commit()
        return calculated


def get_rewards_summary(db_path: str = DB_PATH) -> list[dict]:
    """
    Read from payer_rewards table.
    Return all records sorted by tier (Gold first) then on_time_rate descending.
    """
    with _get_conn(db_path) as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT id, account_name, total_invoices, on_time_payments, early_payments,
                   on_time_rate, tier, rebate_pct, reward_label, tier_updated_at,
                   at_risk_of_downgrade
            FROM payer_rewards
            ORDER BY
                CASE tier
                    WHEN 'Gold' THEN 0
                    WHEN 'Silver' THEN 1
                    WHEN 'Bronze' THEN 2
                    ELSE 3
                END,
                on_time_rate DESC,
                account_name ASC
            """
        ).fetchall()
    return [_record(row) for row in rows]


def get_reward_for_account(account_name: str, db_path: str = DB_PATH) -> dict | None:
    """
    Return reward record for a specific account_name.
    Return None if not found.
    """
    with _get_conn(db_path) as conn:
        _ensure_schema(conn)
        row = conn.execute(
            """
            SELECT id, account_name, total_invoices, on_time_payments, early_payments,
                   on_time_rate, tier, rebate_pct, reward_label, tier_updated_at,
                   at_risk_of_downgrade
            FROM payer_rewards
            WHERE account_name = ?
            """,
            (account_name,),
        ).fetchone()
    return _record(row) if row is not None else None


def apply_rebate_to_invoice(invoice_id: str, db_path: str = DB_PATH) -> dict:
    """
    Look up the account's reward tier.
    If Gold or Silver, apply rebate_pct to the invoice outstanding_amount.
    Update reward_rebate_pct and reward_tier on the invoice row.
    Return the updated invoice data.
    """
    with _get_conn(db_path) as conn:
        _ensure_schema(conn)
        invoice = conn.execute(
            "SELECT * FROM invoices WHERE invoice_id = ?",
            (invoice_id,),
        ).fetchone()
        if invoice is None:
            raise ValueError(f"Invoice '{invoice_id}' not found")

        account_name = str(invoice["account_name"])
        reward = get_reward_for_account(account_name, db_path)
        tier = str(reward["tier"]) if reward else ""
        rebate_pct = float(reward["rebate_pct"] or 0) if reward and tier in {"Gold", "Silver"} else 0.0

        conn.execute(
            """
            UPDATE invoices
               SET reward_rebate_pct = ?,
                   reward_tier = ?,
                   updated_at = date('now')
             WHERE invoice_id = ?
            """,
            (rebate_pct, tier if rebate_pct > 0 else "", invoice_id),
        )
        conn.commit()

        updated = conn.execute(
            "SELECT * FROM invoices WHERE invoice_id = ?",
            (invoice_id,),
        ).fetchone()

    result = dict(updated)
    outstanding_amount = float(result.get("invoice_amount") or 0) - float(result.get("amount_paid") or 0)
    result["outstanding_amount"] = round(outstanding_amount, 2)
    result["reward_rebate_amount"] = round(outstanding_amount * rebate_pct / 100, 2)
    return result
