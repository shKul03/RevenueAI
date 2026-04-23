"""
DSO analytics for the Revenue Cycle Intelligence POC.

The current source data has invoice, due, payment, interaction, and task dates.
Hospital lifecycle timestamps such as discharge and document submission are not
yet captured, so those bottleneck stages are modeled from observed payment lag
and clearly marked in the API response.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd


DB_PATH = "revenue_poc.db"
TRAILING_SALES_DAYS = 90


@contextmanager
def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _round(value: float, digits: int = 1) -> float:
    if pd.isna(value) or np.isinf(value):
        return 0.0
    return round(float(value), digits)


def _dated(df: pd.DataFrame) -> pd.DataFrame:
    dated = df.copy()
    for column in ["invoice_date", "due_date", "payment_date"]:
        if column in dated.columns:
            dated[column] = pd.to_datetime(dated[column], errors="coerce")
    return dated


def _paid_amount_as_of(row: pd.Series, as_of: date) -> float:
    payment_date = row.get("payment_date")
    amount_paid = float(row.get("amount_paid", 0) or 0)

    if pd.isna(payment_date):
        return amount_paid
    if payment_date.date() <= as_of:
        return amount_paid
    return 0.0


def _dso_snapshot(current_df: pd.DataFrame, as_of: date) -> dict[str, Any]:
    current = _dated(current_df)
    current = current.dropna(subset=["invoice_date"])
    current = current[current["invoice_date"].dt.date <= as_of].copy()

    if current.empty:
        return {
            "dso": 0.0,
            "accounts_receivable": 0.0,
            "average_daily_sales": 0.0,
            "trailing_sales": 0.0,
        }

    current["paid_as_of"] = current.apply(lambda row: _paid_amount_as_of(row, as_of), axis=1)
    current["outstanding_as_of"] = (
        current["invoice_amount"].astype(float) - current["paid_as_of"].astype(float)
    ).clip(lower=0)

    window_start = as_of - timedelta(days=TRAILING_SALES_DAYS - 1)
    sales_window = current[
        (current["invoice_date"].dt.date >= window_start)
        & (current["invoice_date"].dt.date <= as_of)
    ]
    if sales_window.empty:
        sales_window = current
        first_invoice_date = current["invoice_date"].min().date()
        period_days = max(1, (as_of - first_invoice_date).days + 1)
    else:
        period_days = TRAILING_SALES_DAYS

    trailing_sales = float(sales_window["invoice_amount"].sum())
    average_daily_sales = trailing_sales / period_days if trailing_sales else 0.0
    accounts_receivable = float(current["outstanding_as_of"].sum())
    dso = accounts_receivable / average_daily_sales if average_daily_sales else 0.0

    return {
        "dso": _round(dso),
        "accounts_receivable": _round(accounts_receivable, 2),
        "average_daily_sales": _round(average_daily_sales, 2),
        "trailing_sales": _round(trailing_sales, 2),
    }


def _impact_level(days: float) -> str:
    if days >= 18:
        return "High"
    if days >= 7:
        return "Medium"
    return "Low"


def _bottleneck_stages(historical_df: pd.DataFrame) -> list[dict[str, Any]]:
    historical = _dated(historical_df)
    paid = historical.dropna(subset=["invoice_date", "due_date", "payment_date"]).copy()
    paid = paid[paid["amount_paid"].astype(float) > 0]

    if paid.empty:
        return [
            {
                "key": "invoice_generation_delay",
                "stage": "Invoice generation delay",
                "average_days": 2.0,
                "impact_level": "Low",
                "description": "Modeled baseline until discharge timestamps are available.",
            },
            {
                "key": "document_submission_to_insurer",
                "stage": "Document submission to insurer",
                "average_days": 6.0,
                "impact_level": "Medium",
                "description": "Modeled baseline for claim document readiness.",
            },
            {
                "key": "insurer_processing_time",
                "stage": "Insurer processing time",
                "average_days": 21.0,
                "impact_level": "High",
                "description": "Modeled insurer adjudication cycle.",
            },
            {
                "key": "payment_receipt_to_bank",
                "stage": "Payment receipt to bank",
                "average_days": 2.5,
                "impact_level": "Low",
                "description": "Modeled banking reconciliation lag.",
            },
        ]

    paid["days_late"] = (paid["payment_date"] - paid["due_date"]).dt.days.clip(lower=0)
    paid["cycle_days"] = (paid["payment_date"] - paid["invoice_date"]).dt.days.clip(lower=1)
    paid["is_insurer_flow"] = paid["payer_category"].astype(str).str.contains(
        "INS|TPA|GOVERNMENT", case=False, regex=True
    )

    paid["invoice_generation_delay"] = (1.5 + paid["days_late"] * 0.08).clip(lower=1, upper=7)
    paid["document_submission_to_insurer"] = np.where(
        paid["is_insurer_flow"],
        5.0 + paid["days_late"] * 0.22,
        2.0 + paid["days_late"] * 0.08,
    )
    paid["payment_receipt_to_bank"] = (2.0 + paid["days_late"] * 0.08).clip(lower=1, upper=8)
    paid["insurer_processing_time"] = (
        paid["cycle_days"]
        - paid["invoice_generation_delay"]
        - paid["document_submission_to_insurer"]
        - paid["payment_receipt_to_bank"]
    ).clip(lower=5)

    definitions = [
        (
            "invoice_generation_delay",
            "Invoice generation delay",
            "Estimated lag from patient discharge to bill finalization.",
        ),
        (
            "document_submission_to_insurer",
            "Document submission to insurer",
            "Estimated time to prepare and submit required claim documents.",
        ),
        (
            "insurer_processing_time",
            "Insurer processing time",
            "Observed payment cycle remainder after provider-controlled steps.",
        ),
        (
            "payment_receipt_to_bank",
            "Payment receipt to bank",
            "Estimated lag between payer release and bank reconciliation.",
        ),
    ]

    stages = []
    for key, stage, description in definitions:
        average_days = _round(float(paid[key].mean()))
        stages.append({
            "key": key,
            "stage": stage,
            "average_days": average_days,
            "impact_level": _impact_level(average_days),
            "description": description,
        })

    return stages


def _read_table(table_name: str) -> pd.DataFrame:
    with _get_conn() as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        if exists is None:
            return pd.DataFrame()
        return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)


def _reminder_to_response_metric() -> tuple[float | None, int]:
    interactions = _read_table("interactions")
    if interactions.empty:
        return None, 0

    interactions["created_date"] = pd.to_datetime(interactions["created_date"], errors="coerce")
    observations: list[int] = []

    for _, invoice_events in interactions.groupby("invoice_id"):
        reminders = invoice_events[invoice_events["interaction_type"] == "reminder_sent"]
        responses = invoice_events[invoice_events["interaction_type"] == "response_received"]
        if reminders.empty or responses.empty:
            continue

        for _, reminder in reminders.iterrows():
            later_responses = responses[responses["created_date"] >= reminder["created_date"]]
            if later_responses.empty:
                continue
            delta = (later_responses["created_date"].min() - reminder["created_date"]).days
            observations.append(max(0, int(delta)))

    if not observations:
        return None, 0
    return _round(float(np.mean(observations))), len(observations)


def _dispute_to_documents_metric() -> tuple[float | None, int]:
    tasks = _read_table("tasks")
    if tasks.empty:
        return None, 0

    tasks["created_date"] = pd.to_datetime(tasks["created_date"], errors="coerce")
    tasks["due_date"] = pd.to_datetime(tasks["due_date"], errors="coerce")
    dispute_tasks = tasks[tasks["task_type"].astype(str).str.contains("Dispute", case=False, na=False)].copy()
    dispute_tasks = dispute_tasks.dropna(subset=["created_date", "due_date"])

    if dispute_tasks.empty:
        return None, 0

    days = (dispute_tasks["due_date"] - dispute_tasks["created_date"]).dt.days.clip(lower=1)
    return _round(float(days.mean())), int(len(days))


def _process_efficiency_tracker(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reminder_response_days, reminder_observations = _reminder_to_response_metric()
    dispute_docs_days, dispute_observations = _dispute_to_documents_metric()
    insurer_stage = next(
        (stage for stage in stages if stage["key"] == "insurer_processing_time"),
        {"average_days": 18.0},
    )

    rows = [
        {
            "transition": "Reminder Sent -> Response Received",
            "average_days": reminder_response_days if reminder_response_days is not None else 4.0,
            "observed_count": reminder_observations,
            "benchmark_days": 3.0,
            "source": "Observed" if reminder_response_days is not None else "Modeled",
        },
        {
            "transition": "Disputed Issue -> Documents Sent",
            "average_days": dispute_docs_days if dispute_docs_days is not None else 3.5,
            "observed_count": dispute_observations,
            "benchmark_days": 3.0,
            "source": "Observed" if dispute_docs_days is not None else "Modeled",
        },
        {
            "transition": "Documents Sent -> Insurer Processing Complete",
            "average_days": _round(float(insurer_stage["average_days"])),
            "observed_count": 0,
            "benchmark_days": 18.0,
            "source": "Modeled",
        },
        {
            "transition": "Payment Commitment -> Bank Receipt",
            "average_days": 3.0,
            "observed_count": 0,
            "benchmark_days": 3.0,
            "source": "Modeled",
        },
    ]

    for row in rows:
        row["status"] = "On Track" if row["average_days"] <= row["benchmark_days"] else "Needs Attention"

    return rows


def _recommendation(
    current_dso: float,
    average_daily_sales: float,
    stages: list[dict[str, Any]],
) -> dict[str, Any]:
    doc_stage = next(
        (stage for stage in stages if stage["key"] == "document_submission_to_insurer"),
        {"average_days": 6.0},
    )
    reduction_days = 5 if float(doc_stage["average_days"]) >= 5 else max(1, round(float(doc_stage["average_days"]) / 2))
    projected_dso = max(0.0, current_dso - reduction_days)
    faster_cash_flow = average_daily_sales * reduction_days

    return {
        "target_stage": "Document submission to insurer",
        "current_days": _round(float(doc_stage["average_days"])),
        "reduction_days": reduction_days,
        "projected_dso": _round(projected_dso),
        "faster_cash_flow": _round(faster_cash_flow, 2),
        "narrative": (
            f"Reduce doc submission time by {reduction_days} days -> "
            f"DSO drops to {_round(projected_dso)} days -> "
            f"INR {_round(faster_cash_flow, 0):,.0f} faster cash flow."
        ),
    }


def build_dso_analytics(current_df: pd.DataFrame, historical_df: pd.DataFrame) -> dict[str, Any]:
    today = date.today()
    current_snapshot = _dso_snapshot(current_df, today)
    previous_snapshot = _dso_snapshot(current_df, today - timedelta(days=30))
    stages = _bottleneck_stages(historical_df)

    trend_days = _round(current_snapshot["dso"] - previous_snapshot["dso"])
    if trend_days > 0:
        trend_direction = "Up"
    elif trend_days < 0:
        trend_direction = "Down"
    else:
        trend_direction = "Flat"

    return {
        "as_of": today.isoformat(),
        "current_dso": current_snapshot["dso"],
        "last_month_dso": previous_snapshot["dso"],
        "trend_days": trend_days,
        "trend_direction": trend_direction,
        "total_accounts_receivable": current_snapshot["accounts_receivable"],
        "average_daily_sales": current_snapshot["average_daily_sales"],
        "trailing_sales": current_snapshot["trailing_sales"],
        "bottleneck_stages": stages,
        "ai_recommendation": _recommendation(
            current_snapshot["dso"],
            current_snapshot["average_daily_sales"],
            stages,
        ),
        "process_efficiency": _process_efficiency_tracker(stages),
        "data_notes": [
            "Current DSO uses active invoice AR divided by trailing 90-day average daily sales.",
            "Discharge, document submission, and bank receipt timestamps are modeled until HMIS/claims integrations are connected.",
        ],
    }
