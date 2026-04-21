# Start server with: uvicorn api:app --reload --port 8000

from __future__ import annotations

import sqlite3
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
import logging
import json
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from data_ingestor import load_data
from defaulter_scoring import build_payer_profiles, enrich_current_with_risk
from dispatch import dispatch_message, Channel
from interactions import (
    get_interactions_by_invoice,
    get_last_reminder_date,
    get_reminder_count,
    init_interactions_db,
    log_reminder_sent,
    log_response_received,
)
from message_generator import generate_reminder_message
from penalty_incentive import apply_financials
from queue_prioritiser import build_priority_queue
from response_triage import classify_response, schedule_next_reminder, triage_action
from task_management import add_audit_note, create_task, init_db, update_task_status


DB_PATH = "revenue_poc.db"
QUEUE_RESPONSE_COLUMNS = [
    "queue_rank",
    "invoice_id",
    "account_name",
    "aging_bucket",
    "aging_days",
    "outstanding",
    "incentive_amount",
    "penalty_amount",
    "net_payable",
    "financial_note",
    "risk_label",
    "recommended_channel",
    "reminder_send_today",
    "next_reminder_channel",
]
PROFILE_RESPONSE_COLUMNS = [
    "account_name",
    "payer_category",
    "risk_score",
    "risk_label",
    "defaulter_flag",
    "writeoff_rate",
    "partial_rate",
    "recovery_rate",
    "avg_days_late",
]
TASK_COLUMNS = [
    "task_id",
    "invoice_id",
    "account_name",
    "task_type",
    "status",
    "assigned_to",
    "created_date",
    "due_date",
    "escalation_flag",
    "audit_log",
]

app = FastAPI(title="Smart Revenue Collector API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TaskUpdateRequest(BaseModel):
    status: str
    note: str = ""


class ReminderRequest(BaseModel):
    invoice_id: str
    channel: str | None = None  # ← user's chosen channel (optional, falls back to AI recommended)


class DispatchRequest(BaseModel):
    customerId: str
    channel: str
    message: str


class TriageRequest(BaseModel):
    invoice_id: str
    response_text: str


_cache_lock = Lock()
_pipeline_cache: dict[str, Any] = {
    "queue_df": None,
    "profiles_df": None,
}


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _sanitize_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _records(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    return [
        {column: _sanitize_value(row[column]) for column in columns}
        for row in df[columns].to_dict(orient="records")
    ]


def _invoice_exists(invoice_id: str) -> bool:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM invoices WHERE invoice_id = ? LIMIT 1",
            (invoice_id,),
        ).fetchone()
    return row is not None


def _get_task_by_id(task_id: str) -> dict[str, Any] | None:
    with _get_conn() as conn:
        row = conn.execute(
            f"""
            SELECT {", ".join(TASK_COLUMNS)}
            FROM tasks
            WHERE task_id = ?
            """,
            (task_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def _fetch_open_tasks_direct() -> list[dict[str, Any]]:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT {", ".join(TASK_COLUMNS)}
            FROM tasks
            WHERE status IN ('Open', 'In Progress')
            ORDER BY escalation_flag DESC, created_date ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def _build_profiles_with_category(historical: pd.DataFrame) -> pd.DataFrame:
    profiles = build_payer_profiles(historical)
    payer_category = (
        historical[["account_name", "payer_category"]]
        .dropna(subset=["account_name"])
        .groupby("account_name")["payer_category"]
        .agg(
            lambda values: values.mode().iat[0]
            if not values.mode().empty
            else values.iloc[0]
        )
        .reset_index()
    )
    profiles = profiles.merge(payer_category, on="account_name", how="left")
    return profiles


def _compute_pipeline_state() -> tuple[pd.DataFrame, pd.DataFrame]:
    init_db()
    init_interactions_db()

    current, historical = load_data()
    profiles = _build_profiles_with_category(historical)
    enriched = enrich_current_with_risk(current, profiles)
    with_financials = apply_financials(enriched)
    queue = build_priority_queue(with_financials)

    # ✅ HARD CHECK
    required_cols = ["incentive_amount", "penalty_amount", "financial_note"]
    for col in required_cols:
        if col not in queue.columns:
            raise Exception(f"{col} missing after queue build")
        
    print(queue.columns.tolist())

    schedules = queue.apply(
        lambda row: schedule_next_reminder(
            aging_days=int(row["aging_days"]),
            reminders_sent=get_reminder_count(row["invoice_id"]),
            last_reminder_date=get_last_reminder_date(row["invoice_id"]),
        ),
        axis=1,
    )
    queue["reminder_send_today"] = schedules.apply(lambda item: item["send_today"])
    queue["next_reminder_channel"] = schedules.apply(lambda item: item["channel"])

    return queue, profiles


def _ensure_pipeline_state() -> tuple[pd.DataFrame, pd.DataFrame]:
    with _cache_lock:
        if _pipeline_cache["queue_df"] is None or _pipeline_cache["profiles_df"] is None:
            try:
                queue_df, profiles_df = _compute_pipeline_state()
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Pipeline error: {exc}",
                ) from exc
            _pipeline_cache["queue_df"] = queue_df
            _pipeline_cache["profiles_df"] = profiles_df

        return _pipeline_cache["queue_df"], _pipeline_cache["profiles_df"]


def _clear_pipeline_cache() -> None:
    with _cache_lock:
        _pipeline_cache["queue_df"] = None
        _pipeline_cache["profiles_df"] = None


def _get_queue_row(invoice_id: str) -> pd.Series:
    queue_df, _ = _ensure_pipeline_state()
    match = queue_df[queue_df["invoice_id"] == invoice_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Invoice '{invoice_id}' not found")
    return match.iloc[0]


def _channel_for_generator(recommended_channel: str) -> str:
    """Normalise any channel string to the three values message_generator understands."""
    channel = recommended_channel.lower()
    if "field visit" in channel or "email" in channel:
        return "email"
    if "whatsapp" in channel:
        return "whatsapp"
    return "sms"


def _parse_channel(raw: str) -> Channel:
    """Parse a user-supplied channel string into a strict Channel literal."""
    normalized = raw.lower().strip()
    if "whatsapp" in normalized:
        return "whatsapp"
    if "sms" in normalized:
        return "sms"
    return "email"


def _category_value(category: Any) -> str:
    return getattr(category, "value", str(category))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/queue")
def get_queue() -> list[dict[str, Any]]:
    queue_df, _ = _ensure_pipeline_state()
    return _records(queue_df, QUEUE_RESPONSE_COLUMNS)


@app.get("/api/profiles")
def get_profiles() -> list[dict[str, Any]]:
    _, profiles_df = _ensure_pipeline_state()
    return _records(profiles_df, PROFILE_RESPONSE_COLUMNS)


@app.get("/api/tasks")
def get_tasks() -> list[dict[str, Any]]:
    return _fetch_open_tasks_direct()


@app.put("/api/tasks/{task_id}")
def put_task(task_id: str, payload: TaskUpdateRequest) -> dict[str, Any]:
    try:
        payload.status = payload.status.capitalize()
        updated = update_task_status(task_id, payload.status)
    except ValueError as exc:
        print(f"STATUS ERROR: {payload.status}\nActual error: {exc}")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        print(f"STATUS ERROR: {payload.status}\nActual error: {exc}")
        raise HTTPException(status_code=500, detail=f"Task update failed: {exc}") from exc

    if not updated:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")

    if payload.note:
        try:
            add_audit_note(task_id, payload.note)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Audit note update failed: {exc}") from exc

    task = _get_task_by_id(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
    return task


@app.post("/api/reminders/generate")
def generate_reminder(payload: ReminderRequest) -> dict[str, str]:
    row = _get_queue_row(payload.invoice_id)

    # AI-recommended channel (always computed from scoring)
    ai_recommended_channel = str(row["recommended_channel"])

    # Channel to actually generate the message for:
    # use user's choice if provided, otherwise fall back to AI recommendation
    logging.info("USER CHANNEL CHOICE: %s | AI RECOMMENDED: %s", payload.channel, ai_recommended_channel)
    user_channel = payload.channel if payload.channel else ai_recommended_channel
    generator_channel = _channel_for_generator(user_channel)

    try:
        message = generate_reminder_message(
            row,
            channel=generator_channel,   # ← uses user choice
        )
        log_reminder_sent(
            invoice_id=str(row["invoice_id"]),
            account_name=str(row["account_name"]),
            channel=user_channel,
            message_text=message,
        )
        _clear_pipeline_cache()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reminder generation failed: {exc}") from exc

    return {
        "invoice_id": str(row["invoice_id"]),
        "channel": user_channel,                  # ← what the message was generated for
        "ai_recommended_channel": ai_recommended_channel,  # ← AI suggestion (for UI badge)
        "message": message,
    }


@app.post("/api/triage")
def post_triage(payload: TriageRequest) -> dict[str, Any]:
    row = _get_queue_row(payload.invoice_id)

    try:
        classification = classify_response(payload.invoice_id, payload.response_text)
        action = triage_action(classification, int(row["aging_days"]))
        log_response_received(
            invoice_id=str(row["invoice_id"]),
            account_name=str(row["account_name"]),
            channel="inbound",
            response_text=payload.response_text,
            ai_classification=_category_value(classification["category"]),
        )
        task_created = False
        if action.get("create_task"):
            create_task(
                invoice_id=str(row["invoice_id"]),
                account_name=str(row["account_name"]),
                task_type=str(action.get("task_type") or "General Follow-up"),
                aging_days=int(row["aging_days"]),
            )
            task_created = True
        _clear_pipeline_cache()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Triage failed: {exc}") from exc

    return {
        "invoice_id": str(row["invoice_id"]),
        "category": _category_value(classification["category"]),
        "summary": classification["summary"],
        "triage_action": action,
        "task_created": task_created,
    }


@app.post("/api/dispatch")
def dispatch_reminder(payload: DispatchRequest) -> dict[str, Any]:
    row = _get_queue_row(payload.customerId)
    account_name = str(row["account_name"])

    # Strictly use the channel the user selected — no override
    channel: Channel = _parse_channel(payload.channel)

    try:
        result = dispatch_message(
            invoice_id=payload.customerId,
            account_name=account_name,
            channel=channel,
            message=payload.message,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dispatch failed: {exc}") from exc

    if not result.success:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "All channels failed",
                "attempted_channels": result.attempted_channels,
                "last_error": result.error,
            },
        )

    try:
        log_reminder_sent(
            invoice_id=payload.customerId,
            account_name=account_name,
            channel=result.channel_used,
            message_text=payload.message,
        )
        _clear_pipeline_cache()
    except Exception:
        pass

    return {
        "invoice_id": payload.customerId,
        "success": True,
        "channel_requested": channel,
        "channel_used": result.channel_used,
        "fallback_used": result.channel_used != channel,
        "attempted_channels": result.attempted_channels,
        "message_sid": result.message_sid,
    }


@app.get("/api/interactions/{invoice_id}")
def get_interactions(invoice_id: str) -> list[dict[str, Any]]:
    if not _invoice_exists(invoice_id):
        raise HTTPException(status_code=404, detail=f"Invoice '{invoice_id}' not found")
    return get_interactions_by_invoice(invoice_id)

@app.get("/api/ai-summary")
def ai_summary():
    try:
        queue_df, _ = _ensure_pipeline_state()
        top5 = _records(queue_df, QUEUE_RESPONSE_COLUMNS)[:5]

        payload = {
            "model": "llama3.2:3b",
            "stream": False,
            "prompt": (
                "You are a revenue collection assistant for Apex Care Multispeciality Hospital. "
                "Summarize in 2-3 sentences why these accounts are the highest priority in the "
                "collection queue. Be specific about names, outstanding amounts, aging, and risk factors.\n\n"
                f"Top queue entries:\n{json.dumps(top5, indent=2)}"
            ),
        }
        logging.info("Sending request to Ollama...")
        response = requests.post("http://10.30.1.34:11434/api/generate", json=payload, timeout=60)
        logging.info("Ollama status: %s", response.status_code)
        logging.info("Ollama response: %s", response.text[:500])
        response.raise_for_status()
        return {"summary": response.json()["response"]}
    except Exception as exc:
        logging.error("AI summary failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

@app.get("/api/debug/payer-categories")
def debug_payer_categories():
    with _get_conn() as conn:
        rows = conn.execute("SELECT DISTINCT payer_category FROM invoices").fetchall()
    return {"categories": [r["payer_category"] for r in rows]}



@app.get("/api/debug/refresh")
def force_refresh():
    _clear_pipeline_cache()
    return {"status": "cache cleared"}