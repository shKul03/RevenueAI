"""
Behavioral scorecards for payer profiles.

This module combines payer history and reminder-response behavior to infer
preferred channels, likely contact windows, and fallback confidence layers for
accounts that do not yet have enough vendor-specific history.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd

from config import DB_PATH

HIGH_VALUE_THRESHOLD = 50_000
DEFAULT_SEND_WINDOWS = {
    "Email": "08:30-10:30",
    "WhatsApp": "10:00-12:00",
    "SMS": "12:00-14:00",
}
SEGMENT_DEFAULTS = {
    "INS & TPA": {"channel": "Email", "day": "Tuesday"},
    "GOVERNMENT": {"channel": "Email", "day": "Wednesday"},
    "CORPORATE": {"channel": "Email", "day": "Thursday"},
    "PAY PATIENT": {"channel": "WhatsApp", "day": "Saturday"},
    "SELF-PAY": {"channel": "WhatsApp", "day": "Saturday"},
}
GLOBAL_DEFAULT = {"channel": "Email", "day": "Tuesday"}


@contextmanager
def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _dated(df: pd.DataFrame) -> pd.DataFrame:
    dated = df.copy()
    for column in ["invoice_date", "due_date", "payment_date", "created_date"]:
        if column in dated.columns:
            dated[column] = pd.to_datetime(dated[column], errors="coerce")
    return dated


def _normalize_channel(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if "whatsapp" in normalized:
        return "WhatsApp"
    if "sms" in normalized:
        return "SMS"
    return "Email"


def _read_interactions() -> pd.DataFrame:
    with _get_conn() as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'interactions'"
        ).fetchone()
        if exists is None:
            return pd.DataFrame()
        return pd.read_sql_query(
            """
            SELECT invoice_id, account_name, interaction_type, channel, created_date
            FROM interactions
            ORDER BY created_date ASC, rowid ASC
            """,
            conn,
        )


def _history_patterns(historical_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    historical = _dated(historical_df)
    paid = historical.dropna(subset=["invoice_date", "payment_date"]).copy()
    paid["days_to_pay"] = (paid["payment_date"] - paid["invoice_date"]).dt.days.clip(lower=1)

    if paid.empty:
        return pd.DataFrame(), pd.DataFrame(), 45.0

    account_patterns = (
        paid.groupby("account_name")["days_to_pay"]
        .agg(avg_days_to_pay="mean", history_count="count")
        .reset_index()
    )
    segment_patterns = (
        paid.groupby("payer_category")["days_to_pay"]
        .agg(avg_days_to_pay="mean", history_count="count")
        .reset_index()
    )
    return account_patterns, segment_patterns, float(paid["days_to_pay"].mean())


def _account_catalog(
    queue_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    current_df: pd.DataFrame,
) -> pd.DataFrame:
    current = current_df.copy()
    current["outstanding"] = pd.to_numeric(current["outstanding"], errors="coerce").fillna(0)

    outstanding_by_account = (
        current.groupby("account_name")["outstanding"].sum().reset_index(name="total_outstanding_balance")
    )

    queue_accounts = (
        queue_df[["account_name"]]
        .drop_duplicates()
        .merge(profiles_df[["account_name", "payer_category"]], on="account_name", how="left")
        .merge(outstanding_by_account, on="account_name", how="left")
    )
    queue_accounts["total_outstanding_balance"] = queue_accounts["total_outstanding_balance"].fillna(0.0)
    return queue_accounts


def _reminder_observations(interactions_df: pd.DataFrame) -> pd.DataFrame:
    interactions = _dated(interactions_df)
    if interactions.empty:
        return pd.DataFrame()

    observations: list[dict[str, Any]] = []

    for _, invoice_events in interactions.groupby(["account_name", "invoice_id"], sort=False):
        invoice_events = invoice_events.sort_values("created_date")
        reminders = invoice_events[invoice_events["interaction_type"] == "reminder_sent"]
        responses = invoice_events[invoice_events["interaction_type"] == "response_received"]

        for _, reminder in reminders.iterrows():
            next_reminders = reminders[reminders["created_date"] > reminder["created_date"]]
            next_cutoff = next_reminders["created_date"].min() if not next_reminders.empty else pd.Timestamp.max
            reminder_responses = responses[
                (responses["created_date"] >= reminder["created_date"])
                & (responses["created_date"] < next_cutoff)
            ]
            created_date = reminder["created_date"]
            if pd.isna(created_date):
                continue

            observations.append({
                "account_name": reminder["account_name"],
                "invoice_id": reminder["invoice_id"],
                "channel": _normalize_channel(reminder.get("channel")),
                "send_day": created_date.day_name(),
                "responded": not reminder_responses.empty,
            })

    return pd.DataFrame(observations)


def _rank_preference(
    observations: pd.DataFrame,
    payer_lookup: pd.DataFrame,
    group_column: str,
    metric_column: str,
) -> pd.DataFrame:
    if observations.empty:
        return pd.DataFrame()

    merged = observations.merge(payer_lookup, on="account_name", how="left")
    performance = (
        merged.groupby([group_column, metric_column])["responded"]
        .agg(response_rate="mean", sample_size="count")
        .reset_index()
    )
    ranked = performance.sort_values(
        [group_column, "response_rate", "sample_size", metric_column],
        ascending=[True, False, False, True],
    )
    return ranked.drop_duplicates(subset=[group_column], keep="first")


def _vendor_ignored_reminders(observations: pd.DataFrame) -> pd.DataFrame:
    if observations.empty:
        return pd.DataFrame(columns=["account_name", "ignored_reminders", "observed_reminders"])

    summary = (
        observations.groupby("account_name")["responded"]
        .agg(
            ignored_reminders=lambda values: int((~values).sum()),
            observed_reminders="count",
        )
        .reset_index()
    )
    return summary


def _lookup_value(
    account_name: str,
    payer_category: str,
    vendor_df: pd.DataFrame,
    segment_df: pd.DataFrame,
    key_column: str,
    default_value: Any,
) -> tuple[Any, str]:
    vendor_match = vendor_df[vendor_df["account_name"] == account_name]
    if not vendor_match.empty:
        return vendor_match.iloc[0][key_column], "Vendor-specific history"

    segment_match = segment_df[segment_df["payer_category"] == payer_category]
    if not segment_match.empty:
        return segment_match.iloc[0][key_column], "Segment-level pattern"

    return default_value, "Global hospital trend"


def build_behavioral_scorecards(
    queue_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    current_df: pd.DataFrame,
    historical_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    accounts = _account_catalog(queue_df, profiles_df, current_df)
    interactions = _read_interactions()
    observations = _reminder_observations(interactions)
    account_history, segment_history, global_avg_days = _history_patterns(historical_df)

    payer_lookup = accounts[["account_name", "payer_category"]].drop_duplicates()
    observation_with_segment = observations.merge(payer_lookup, on="account_name", how="left") if not observations.empty else pd.DataFrame()

    vendor_channel = _rank_preference(observations, payer_lookup, "account_name", "channel")
    segment_channel = _rank_preference(observations, payer_lookup, "payer_category", "channel")
    vendor_day = _rank_preference(observations, payer_lookup, "account_name", "send_day")
    segment_day = _rank_preference(observations, payer_lookup, "payer_category", "send_day")
    ignored_summary = _vendor_ignored_reminders(observations)

    global_channel = (
        observation_with_segment.groupby("channel")["responded"].mean().sort_values(ascending=False).index[0]
        if not observation_with_segment.empty
        else GLOBAL_DEFAULT["channel"]
    )
    global_day = (
        observation_with_segment.groupby("send_day")["responded"].mean().sort_values(ascending=False).index[0]
        if not observation_with_segment.empty
        else GLOBAL_DEFAULT["day"]
    )

    scorecards: list[dict[str, Any]] = []

    for _, row in accounts.iterrows():
        account_name = str(row["account_name"])
        payer_category = str(row.get("payer_category") or "Unknown")
        total_outstanding = float(row.get("total_outstanding_balance", 0) or 0)

        avg_days_to_pay, history_layer = _lookup_value(
            account_name,
            payer_category,
            account_history,
            segment_history,
            "avg_days_to_pay",
            global_avg_days,
        )

        vendor_channel_match = vendor_channel[vendor_channel["account_name"] == account_name]
        segment_channel_match = segment_channel[segment_channel["payer_category"] == payer_category]
        if not vendor_channel_match.empty:
            preferred_channel = str(vendor_channel_match.iloc[0]["channel"])
            channel_layer = "Vendor-specific history"
        elif not segment_channel_match.empty:
            preferred_channel = str(segment_channel_match.iloc[0]["channel"])
            channel_layer = "Segment-level pattern"
        else:
            preferred_channel = SEGMENT_DEFAULTS.get(payer_category, GLOBAL_DEFAULT)["channel"]
            channel_layer = "Global hospital trend"
            if observation_with_segment.empty:
                preferred_channel = global_channel

        vendor_day_match = vendor_day[vendor_day["account_name"] == account_name]
        segment_day_match = segment_day[segment_day["payer_category"] == payer_category]
        if not vendor_day_match.empty:
            best_send_day = str(vendor_day_match.iloc[0]["send_day"])
            day_layer = "Vendor-specific history"
        elif not segment_day_match.empty:
            best_send_day = str(segment_day_match.iloc[0]["send_day"])
            day_layer = "Segment-level pattern"
        else:
            best_send_day = SEGMENT_DEFAULTS.get(payer_category, GLOBAL_DEFAULT)["day"]
            day_layer = "Global hospital trend"
            if observation_with_segment.empty:
                best_send_day = global_day

        history_match = account_history[account_history["account_name"] == account_name]
        vendor_history_count = int(history_match.iloc[0]["history_count"]) if not history_match.empty else 0
        ignored_match = ignored_summary[ignored_summary["account_name"] == account_name]
        ignored_reminders = int(ignored_match.iloc[0]["ignored_reminders"]) if not ignored_match.empty else 0
        observed_reminders = int(ignored_match.iloc[0]["observed_reminders"]) if not ignored_match.empty else 0

        is_new_account = vendor_history_count == 0
        manual_review_required = is_new_account and total_outstanding > HIGH_VALUE_THRESHOLD
        best_send_time_window = DEFAULT_SEND_WINDOWS.get(preferred_channel, DEFAULT_SEND_WINDOWS["Email"])

        fallback_layer = history_layer
        if channel_layer != "Vendor-specific history" or day_layer != "Vendor-specific history":
            fallback_layer = max(
                [history_layer, channel_layer, day_layer],
                key=lambda item: {
                    "Vendor-specific history": 0,
                    "Segment-level pattern": 1,
                    "Global hospital trend": 2,
                }[item],
            )

        scorecards.append({
            "account_name": account_name,
            "payer_category": payer_category,
            "average_days_to_pay": round(float(avg_days_to_pay), 1),
            "ignored_reminders": ignored_reminders,
            "observed_reminders": observed_reminders,
            "total_outstanding_balance": round(total_outstanding, 2),
            "preferred_channel": preferred_channel,
            "best_send_day": best_send_day,
            "best_send_time_window": best_send_time_window,
            "fallback_layer": fallback_layer,
            "vendor_history_count": vendor_history_count,
            "manual_review_required": manual_review_required,
            "is_new_account": is_new_account,
            "note": (
                "New high-value account lacks vendor-specific history. Route for manual finance review."
                if manual_review_required
                else f"Recommendations are based on {fallback_layer.lower()}."
            ),
        })

    return scorecards
