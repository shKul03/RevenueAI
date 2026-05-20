"""
CFO cash-flow forecasting and high-value incentive approvals.

This module keeps forecasting deterministic for the POC while using the live
queue, payer history, and interaction logs as inputs.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from config import DB_PATH

HIGH_VALUE_THRESHOLD = 50_000


@contextmanager
def _get_conn():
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


def init_cfo_db() -> None:
    with _get_conn() as conn:
        _ensure_invoice_approval_columns(conn)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cfo_incentive_approvals (
                invoice_id       TEXT PRIMARY KEY,
                account_name     TEXT NOT NULL,
                discount_percent REAL NOT NULL,
                incentive_amount REAL NOT NULL,
                status           TEXT NOT NULL,
                approved_by      TEXT NOT NULL,
                approved_at      TEXT NOT NULL
            )
            """
        )
        _sync_approved_incentives_to_invoices(conn)


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(row["name"] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def _ensure_invoice_approval_columns(conn: sqlite3.Connection) -> None:
    columns = {
        "incentive_approved": "INTEGER NOT NULL DEFAULT 0",
        "approved_discount_pct": "REAL NOT NULL DEFAULT 0",
        "approved_discount_amount": "REAL NOT NULL DEFAULT 0",
    }
    for column, definition in columns.items():
        if not _column_exists(conn, "invoices", column):
            conn.execute(f"ALTER TABLE invoices ADD COLUMN {column} {definition}")


def _sync_approved_incentives_to_invoices(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        UPDATE invoices
           SET incentive_approved = 1,
               approved_discount_pct = (
                   SELECT discount_percent
                   FROM cfo_incentive_approvals
                   WHERE cfo_incentive_approvals.invoice_id = invoices.invoice_id
                     AND cfo_incentive_approvals.status = 'Approved'
               ),
               approved_discount_amount = (
                   SELECT incentive_amount
                   FROM cfo_incentive_approvals
                   WHERE cfo_incentive_approvals.invoice_id = invoices.invoice_id
                     AND cfo_incentive_approvals.status = 'Approved'
               )
         WHERE EXISTS (
             SELECT 1
             FROM cfo_incentive_approvals
             WHERE cfo_incentive_approvals.invoice_id = invoices.invoice_id
               AND cfo_incentive_approvals.status = 'Approved'
         )
        """
    )


def approve_incentive(
    invoice_id: str,
    account_name: str,
    discount_percent: float,
    incentive_amount: float,
    approved_by: str = "CFO",
) -> dict[str, Any]:
    init_cfo_db()
    approved_at = datetime.now().isoformat(timespec="seconds")

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO cfo_incentive_approvals (
                invoice_id, account_name, discount_percent, incentive_amount,
                status, approved_by, approved_at
            )
            VALUES (?, ?, ?, ?, 'Approved', ?, ?)
            ON CONFLICT(invoice_id) DO UPDATE SET
                account_name = excluded.account_name,
                discount_percent = excluded.discount_percent,
                incentive_amount = excluded.incentive_amount,
                status = 'Approved',
                approved_by = excluded.approved_by,
                approved_at = excluded.approved_at
            """,
            (
                invoice_id,
                account_name,
                discount_percent,
                incentive_amount,
                approved_by,
                approved_at,
            ),
        )
        conn.execute(
            """
            UPDATE invoices
               SET incentive_approved = 1,
                   approved_discount_pct = ?,
                   approved_discount_amount = ?,
                   updated_at = date('now')
             WHERE invoice_id = ?
            """,
            (discount_percent, incentive_amount, invoice_id),
        )
        _sync_approved_incentives_to_invoices(conn)

    return {
        "invoice_id": invoice_id,
        "account_name": account_name,
        "discount_percent": discount_percent,
        "incentive_amount": incentive_amount,
        "status": "Approved",
        "approved_by": approved_by,
        "approved_at": approved_at,
    }


def _approval_lookup() -> dict[str, dict[str, Any]]:
    init_cfo_db()
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT invoice_id, account_name, discount_percent, incentive_amount,
                   status, approved_by, approved_at
            FROM cfo_incentive_approvals
            """
        ).fetchall()
    return {row["invoice_id"]: dict(row) for row in rows}


def _latest_response_lookup() -> dict[str, str]:
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT invoice_id, ai_classification
            FROM interactions
            WHERE interaction_type = 'response_received'
            ORDER BY created_date DESC, rowid DESC
            """
        ).fetchall()

    latest: dict[str, str] = {}
    for row in rows:
        invoice_id = row["invoice_id"]
        if invoice_id not in latest:
            latest[invoice_id] = row["ai_classification"] or ""
    return latest


def _payment_patterns(historical: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    history = historical.copy()
    for column in ["invoice_date", "payment_date"]:
        history[column] = pd.to_datetime(history[column], errors="coerce")

    paid = history.dropna(subset=["invoice_date", "payment_date"]).copy()
    paid["days_to_pay"] = (paid["payment_date"] - paid["invoice_date"]).dt.days.clip(lower=1)

    if paid.empty:
        fallback = 45.0
        return pd.DataFrame(), pd.DataFrame(), fallback

    payer_group = paid.groupby("account_name")["days_to_pay"]
    payer_patterns = payer_group.agg(
        avg_days_to_pay="mean",
        p50="median",
    ).reset_index()
    payer_patterns["p10"] = payer_group.quantile(0.1).to_numpy()
    payer_patterns["p90"] = payer_group.quantile(0.9).to_numpy()

    segment_patterns = (
        paid.groupby("payer_category")["days_to_pay"]
        .agg(avg_days_to_pay="mean")
        .reset_index()
    )
    return payer_patterns, segment_patterns, float(paid["days_to_pay"].mean())


def _pattern_for_row(
    row: pd.Series,
    payer_patterns: pd.DataFrame,
    segment_patterns: pd.DataFrame,
    global_avg_days_to_pay: float,
) -> float:
    payer_match = payer_patterns[payer_patterns["account_name"] == row["account_name"]]
    if not payer_match.empty:
        return float(payer_match.iloc[0]["avg_days_to_pay"])

    segment_match = segment_patterns[segment_patterns["payer_category"] == row.get("payer_category")]
    if not segment_match.empty:
        return float(segment_match.iloc[0]["avg_days_to_pay"])

    return global_avg_days_to_pay


def _last_classification(invoice_id: str, latest_responses: dict[str, str]) -> str:
    return latest_responses.get(invoice_id, "").strip()


def _payment_probability(
    row: pd.Series,
    avg_days_to_pay: float,
    latest_responses: dict[str, str],
) -> float:
    latest_classification = _last_classification(str(row["invoice_id"]), latest_responses)
    normalized_classification = latest_classification.lower()
    reminders_sent = int(row.get("reminders_sent", 0) or 0)

    if "payment commitment" in normalized_classification:
        return 0.85

    if reminders_sent >= 3 and (not latest_classification or "no response" in normalized_classification):
        return 0.20

    recovery_rate = row.get("recovery_rate")
    probability = 0.62 if pd.isna(recovery_rate) else float(recovery_rate)

    if "partial" in normalized_classification:
        probability += 0.08
    if "disputed" in normalized_classification:
        probability -= 0.14
    if "no response" in normalized_classification:
        probability -= 0.18

    risk_score = float(row.get("risk_score", 0) or 0)
    probability -= min(0.25, risk_score / 400)

    aging_days = int(row.get("aging_days", 0) or 0)
    if aging_days <= 0:
        probability += 0.10
    elif aging_days <= 15:
        probability += 0.04
    elif aging_days >= 60:
        probability -= 0.12
    elif aging_days >= 45:
        probability -= 0.08

    invoice_date = pd.to_datetime(row.get("invoice_date"), errors="coerce")
    if not pd.isna(invoice_date):
        current_day = max(1, (pd.Timestamp(date.today()) - invoice_date).days)
        if current_day <= avg_days_to_pay + 7:
            probability += 0.06
        elif current_day > avg_days_to_pay + 30:
            probability -= 0.10

    return float(np.clip(probability, 0.05, 0.95))


def _expected_payment_date(
    row: pd.Series,
    probability: float,
    avg_days_to_pay: float,
    latest_responses: dict[str, str],
) -> date:
    today = date.today()
    latest_classification = _last_classification(str(row["invoice_id"]), latest_responses).lower()

    if "payment commitment" in latest_classification:
        return today + timedelta(days=3)

    invoice_date = pd.to_datetime(row.get("invoice_date"), errors="coerce")
    if pd.isna(invoice_date):
        expected = today + timedelta(days=max(1, round((1 - probability) * 30)))
    else:
        expected = invoice_date.date() + timedelta(days=max(1, round(avg_days_to_pay)))

    if expected < today:
        delay_days = max(1, min(45, round((1 - probability) * 35)))
        expected = today + timedelta(days=delay_days)

    return expected


def _confidence_bucket(probability: float) -> str:
    if probability >= 0.85:
        return "High Confidence"
    if probability >= 0.50:
        return "Medium Confidence"
    return "Low Confidence"


def _forecast_window(predictions: list[dict[str, Any]], days: int) -> dict[str, Any]:
    today = date.today()
    window_end = today + timedelta(days=days)
    in_window = [
        item for item in predictions
        if today <= date.fromisoformat(item["expected_date"]) <= window_end
    ]

    buckets: dict[str, dict[str, Any]] = {
        "High Confidence": {"amount": 0.0, "weighted_amount": 0.0, "count": 0},
        "Medium Confidence": {"amount": 0.0, "weighted_amount": 0.0, "count": 0},
        "Low Confidence": {"amount": 0.0, "weighted_amount": 0.0, "count": 0},
    }

    for item in in_window:
        bucket = buckets[item["confidence_bucket"]]
        bucket["amount"] += float(item["outstanding"])
        bucket["weighted_amount"] += float(item["weighted_amount"])
        bucket["count"] += 1

    weighted_total = sum(bucket["weighted_amount"] for bucket in buckets.values())
    return {
        "days": days,
        "window_end": window_end.isoformat(),
        "weighted_total": round(weighted_total, 2),
        "buckets": buckets,
    }


def _scenario_totals(predictions: list[dict[str, Any]], days: int) -> dict[str, Any]:
    today = date.today()
    window_end = today + timedelta(days=days)
    in_window = [
        item for item in predictions
        if today <= date.fromisoformat(item["expected_date"]) <= window_end
    ]

    def total_with_shift(shift: float) -> float:
        return round(sum(
            float(item["outstanding"]) * float(np.clip(item["payment_probability"] + shift, 0, 1))
            for item in in_window
        ), 2)

    return {
        "days": days,
        "best_case": total_with_shift(0.18),
        "expected": total_with_shift(0.0),
        "worst_case": total_with_shift(-0.22),
    }


def _prediction_sentence(account_name: str, amount: float, typical_day: int, expected_date: str) -> str:
    formatted = date.fromisoformat(expected_date).strftime("%b %d").replace(" 0", " ")
    return f"{account_name} (INR {amount:,.0f}) typically pays on Day {typical_day}. Expected: {formatted}."


def _payer_predictions(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for item in predictions:
        account = item["account_name"]
        entry = grouped.setdefault(
            account,
            {
                "account_name": account,
                "outstanding": 0.0,
                "weighted_probability_sum": 0.0,
                "avg_days_to_pay": [],
                "expected_date": item["expected_date"],
            },
        )
        entry["outstanding"] += float(item["outstanding"])
        entry["weighted_probability_sum"] += float(item["payment_probability"]) * float(item["outstanding"])
        entry["avg_days_to_pay"].append(float(item["historical_avg_days_to_pay"]))
        if item["expected_date"] < entry["expected_date"]:
            entry["expected_date"] = item["expected_date"]

    rows = []
    for entry in grouped.values():
        outstanding = entry["outstanding"]
        probability = entry["weighted_probability_sum"] / outstanding if outstanding else 0
        typical_day = round(float(np.mean(entry["avg_days_to_pay"]))) if entry["avg_days_to_pay"] else 45
        rows.append({
            "account_name": entry["account_name"],
            "outstanding": round(outstanding, 2),
            "payment_probability": round(probability, 2),
            "historical_avg_days_to_pay": typical_day,
            "expected_date": entry["expected_date"],
            "summary": _prediction_sentence(
                entry["account_name"], outstanding, typical_day, entry["expected_date"]
            ),
        })

    return sorted(rows, key=lambda item: item["outstanding"], reverse=True)[:10]


def _incentive_proposals(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    approvals = _approval_lookup()
    proposals = []

    for item in predictions:
        outstanding = float(item["outstanding"])
        if outstanding <= HIGH_VALUE_THRESHOLD:
            continue

        probability = float(item["payment_probability"])
        if probability < 0.35:
            discount_percent = 5.0
        elif probability < 0.60:
            discount_percent = 3.0
        else:
            discount_percent = 2.0

        discount_cost = round(outstanding * (discount_percent / 100), 2)
        expected_recovery_no_incentive = round(outstanding * probability, 2)
        boosted_probability = min(probability + 0.20, 0.95)
        expected_recovery_with_incentive = round((outstanding - discount_cost) * boosted_probability, 2)
        roi_delta = round(expected_recovery_with_incentive - expected_recovery_no_incentive, 2)
        write_off_risk_amount = round(outstanding * (1 - probability), 2)
        approval = approvals.get(item["invoice_id"])

        proposals.append({
            "invoice_id": item["invoice_id"],
            "account_name": item["account_name"],
            "outstanding": round(outstanding, 2),
            "payment_probability": round(probability, 2),
            "discount_percent": discount_percent,
            "incentive_amount": discount_cost,
            "discount_cost": discount_cost,
            "expected_recovery_no_incentive": expected_recovery_no_incentive,
            "expected_recovery_with_incentive": expected_recovery_with_incentive,
            "roi_recommendation": (
                "Offer discount"
                if roi_delta > 0
                else "Hold — recovery likely without incentive"
            ),
            "write_off_risk_amount": write_off_risk_amount,
            "roi_delta": roi_delta,
            "status": approval["status"] if approval else "Pending Approval",
            "approved_by": approval["approved_by"] if approval else None,
            "approved_at": approval["approved_at"] if approval else None,
            "recommendation": (
                f"Offer {discount_percent:.0f}% discount to improve recovery odds on a high-value balance."
            ),
        })

    return sorted(proposals, key=lambda item: item["outstanding"], reverse=True)[:12]


def build_cfo_forecast(
    queue_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    historical_df: pd.DataFrame,
) -> dict[str, Any]:
    init_cfo_db()

    queue = queue_df.merge(
        profiles_df[["account_name", "risk_score", "recovery_rate", "avg_days_late"]],
        on="account_name",
        how="left",
        suffixes=("", "_profile"),
    )

    payer_patterns, segment_patterns, global_avg = _payment_patterns(historical_df)
    latest_responses = _latest_response_lookup()
    predictions: list[dict[str, Any]] = []

    for _, row in queue.iterrows():
        avg_days_to_pay = _pattern_for_row(row, payer_patterns, segment_patterns, global_avg)
        probability = _payment_probability(row, avg_days_to_pay, latest_responses)
        expected_date = _expected_payment_date(row, probability, avg_days_to_pay, latest_responses)
        outstanding = float(row["outstanding"])

        predictions.append({
            "invoice_id": str(row["invoice_id"]),
            "account_name": str(row["account_name"]),
            "payer_category": str(row.get("payer_category", "Unknown")),
            "outstanding": round(outstanding, 2),
            "aging_days": int(row.get("aging_days", 0) or 0),
            "payment_probability": round(probability, 2),
            "confidence_bucket": _confidence_bucket(probability),
            "expected_date": expected_date.isoformat(),
            "historical_avg_days_to_pay": round(avg_days_to_pay, 1),
            "weighted_amount": round(outstanding * probability, 2),
            "latest_response_classification": _last_classification(str(row["invoice_id"]), latest_responses),
            "reminders_sent": int(row.get("reminders_sent", 0) or 0),
        })

    predictions = sorted(predictions, key=lambda item: item["weighted_amount"], reverse=True)

    return {
        "as_of": date.today().isoformat(),
        "forecasts": {
            "next_7_days": _forecast_window(predictions, 7),
            "next_30_days": _forecast_window(predictions, 30),
        },
        "payer_predictions": _payer_predictions(predictions),
        "scenarios": {
            "next_7_days": _scenario_totals(predictions, 7),
            "next_30_days": _scenario_totals(predictions, 30),
        },
        "incentive_approvals": _incentive_proposals(predictions),
        "predictions": predictions[:25],
    }
