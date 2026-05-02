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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import DB_PATH, MODEL, OLLAMA_URL
from cfo_forecast import approve_incentive, build_cfo_forecast, init_cfo_db
from behavioral_scorecard import build_behavioral_scorecards
from data_mapper import confirm_ingestion_preview, create_ingestion_preview, init_ingestion_db
from data_ingestor import load_data
from defaulter_scoring import build_payer_profiles, enrich_current_with_risk
from document_validator import get_rejection_patterns, store_rejection_pattern, validate_document
from dispatch import dispatch_message, Channel
from dso_analytics import build_dso_analytics
from interactions import (
    get_interactions_by_invoice,
    get_last_reminder_date,
    get_reminder_count,
    init_interactions_db,
    log_reminder_sent,
    log_response_received,
)
from message_generator import generate_reminder_message
from payer_rewards import calculate_payer_rewards, get_reward_for_account, get_rewards_summary
from penalty_incentive import apply_financials
from playbook_generator import clear_playbook_cache, generate_intervention_playbook, init_playbook_db
from queue_prioritiser import build_priority_queue
from reminder_strategy import build_strategy_context
from response_triage import classify_response, schedule_next_reminder, triage_action
from task_management import add_audit_note, create_tasks_from_triage, init_db, update_task_status


QUEUE_RESPONSE_COLUMNS = [
    "queue_rank",
    "invoice_id",
    "account_name",
    "aging_bucket",
    "aging_days",
    "outstanding",
    "amount_tier",
    "incentive_amount",
    "incentive_approved",
    "approved_discount_pct",
    "approved_discount_amount",
    "reward_rebate_pct",
    "reward_tier",
    "penalty_amount",
    "net_payable",
    "financial_note",
    "risk_label",
    "recommended_channel",
    "reminder_strategy",
    "reminder_style",
    "max_reminders",
    "reminders_sent",
    "reminder_limit_reached",
    "escalation_threshold_days",
    "escalation_required",
    "manager_involvement",
    "cfo_notification_required",
    "vip_queue_eligible",
    "automated_channels",
    "allowed_channels",
    "playbook_steps",
    "next_action",
    "manual_follow_up_required",
    "reminder_reason",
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


class CfoApprovalRequest(BaseModel):
    approved_by: str = "CFO"


class IngestionConfirmRequest(BaseModel):
    preview_id: str


class RejectionPatternRequest(BaseModel):
    insurer_name: str
    pattern: str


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
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, dict):
        return value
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
    init_cfo_db()
    init_playbook_db()
    init_ingestion_db()
    calculate_payer_rewards(DB_PATH)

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
        
    queue["reminders_sent"] = queue["invoice_id"].apply(get_reminder_count)
    queue["last_reminder_date"] = queue["invoice_id"].apply(get_last_reminder_date)

    strategy_df = pd.DataFrame(
        queue.apply(
            lambda row: build_strategy_context(
                outstanding=float(row["outstanding"]),
                aging_days=int(row["aging_days"]),
                risk_label=str(row.get("risk_label", "")),
                risk_score=float(row.get("risk_score", 0) or 0),
                defaulter_flag=bool(row.get("defaulter_flag", False)),
                reminders_sent=int(row["reminders_sent"]),
            ),
            axis=1,
        ).tolist()
    )
    strategy_columns = [column for column in strategy_df.columns if column in queue.columns]
    if strategy_columns:
        queue = queue.drop(columns=strategy_columns)
    queue = pd.concat([queue.reset_index(drop=True), strategy_df], axis=1)
    queue["recommended_channel"] = queue["next_channel"]

    schedules = queue.apply(
        lambda row: schedule_next_reminder(
            aging_days=int(row["aging_days"]),
            reminders_sent=int(row["reminders_sent"]),
            last_reminder_date=row["last_reminder_date"],
            outstanding=float(row["outstanding"]),
            risk_label=str(row.get("risk_label", "")),
            risk_score=float(row.get("risk_score", 0) or 0),
            defaulter_flag=bool(row.get("defaulter_flag", False)),
        ),
        axis=1,
    )
    queue["reminder_send_today"] = schedules.apply(lambda item: item["send_today"])
    queue["next_reminder_channel"] = schedules.apply(lambda item: item["channel"])
    queue["next_action"] = schedules.apply(lambda item: item["next_action"])
    queue["manual_follow_up_required"] = schedules.apply(lambda item: item["manual_follow_up_required"])
    queue["reminder_reason"] = schedules.apply(lambda item: item["reason"])

    return queue, profiles


def _ensure_pipeline_state() -> tuple[pd.DataFrame, pd.DataFrame]:
    with _cache_lock:
        if _pipeline_cache["queue_df"] is None or _pipeline_cache["profiles_df"] is None:
            try:
                queue_df, profiles_df = _compute_pipeline_state()
            except Exception as exc:
                import traceback
                traceback.print_exc()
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


def _approved_incentive_for_invoice(invoice_id: str) -> dict[str, float] | None:
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT incentive_approved, approved_discount_pct, approved_discount_amount
            FROM invoices
            WHERE invoice_id = ?
            """,
            (invoice_id,),
        ).fetchone()

    if row is None or int(row["incentive_approved"] or 0) != 1:
        return None

    amount = float(row["approved_discount_amount"] or 0)
    pct = float(row["approved_discount_pct"] or 0)
    if amount <= 0 or pct <= 0:
        return None

    return {
        "discount_pct": pct,
        "discount_amount": amount,
    }


def _strategy_for_row(row: pd.Series, reminders_sent: int | None = None) -> dict[str, Any]:
    sent = reminders_sent
    if sent is None:
        sent = int(row.get("reminders_sent", get_reminder_count(str(row["invoice_id"]))) or 0)

    return build_strategy_context(
        outstanding=float(row["outstanding"]),
        aging_days=int(row["aging_days"]),
        risk_label=str(row.get("risk_label", "")),
        risk_score=float(row.get("risk_score", 0) or 0),
        defaulter_flag=bool(row.get("defaulter_flag", False)),
        reminders_sent=sent,
    )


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


def _display_channel(raw: str) -> str:
    channel = _parse_channel(raw)
    if channel == "whatsapp":
        return "WhatsApp"
    if channel == "sms":
        return "SMS"
    return "Email"


def _validate_automated_channel(row: pd.Series, raw_channel: str) -> dict[str, Any]:
    strategy = _strategy_for_row(row)
    _parse_channel(raw_channel)
    return strategy


def _category_value(category: Any) -> str:
    return getattr(category, "value", str(category))


def _normalize_task_status(value: str) -> str:
    normalized = value.strip().lower()
    if normalized == "in progress":
        return "In Progress"
    if normalized == "closed":
        return "Closed"
    return "Open"


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ingestion/preview")
async def preview_ingestion(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        file_bytes = await file.read()
        return create_ingestion_preview(file_bytes, file.filename or "upload.csv")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion preview failed: {exc}") from exc


@app.post("/api/ingestion/confirm")
def confirm_ingestion(payload: IngestionConfirmRequest) -> dict[str, Any]:
    try:
        result = confirm_ingestion_preview(payload.preview_id)
        _clear_pipeline_cache()
        return result
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion import failed: {exc}") from exc


@app.post("/api/documents/validate")
async def validate_claim_document(
    file: UploadFile = File(...),
    insurer_name: str | None = Form(default=None),
) -> dict[str, Any]:
    filename = file.filename or "uploaded-document"
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in {"pdf", "png", "jpg", "jpeg", "tif", "tiff"}:
        raise HTTPException(
            status_code=422,
            detail="Unsupported file type. Upload a PDF, PNG, JPG, JPEG, or TIFF file.",
        )

    try:
        file_bytes = await file.read()
        if not file_bytes:
            return {
                "ocr_engine": "tesseract",
                "checks": [],
                "verdict": "issues_found",
                "estimated_delay_days": 0,
                "summary": "The uploaded file was empty. Please upload a valid claim document.",
                "insurer_name": insurer_name.strip() if insurer_name else None,
                "insurer_specific_notes": [],
                "error": "Empty upload",
            }
        return validate_document(
            file_bytes=file_bytes,
            filename=filename,
            insurer_name=insurer_name,
            db_path=DB_PATH,
            ollama_url=OLLAMA_URL,
            ollama_model=MODEL,
        )
    except Exception as exc:
        logging.error("Document validation failed safely: %s", exc, exc_info=True)
        return {
            "ocr_engine": "tesseract",
            "checks": [],
            "verdict": "issues_found",
            "estimated_delay_days": 0,
            "summary": "Document validation could not be completed. Please review the claim manually before submission.",
            "insurer_name": insurer_name.strip() if insurer_name else None,
            "insurer_specific_notes": [],
            "error": str(exc),
        }


@app.get("/api/documents/rejection-patterns/{insurer_name}")
def get_document_rejection_patterns(insurer_name: str) -> list[dict[str, Any]]:
    try:
        return get_rejection_patterns(insurer_name, DB_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pattern lookup failed: {exc}") from exc


@app.post("/api/documents/rejection-patterns")
def add_document_rejection_pattern(payload: RejectionPatternRequest) -> dict[str, Any]:
    insurer_name = payload.insurer_name.strip()
    pattern = payload.pattern.strip()
    if not insurer_name or not pattern:
        raise HTTPException(status_code=422, detail="insurer_name and pattern are required")

    try:
        store_rejection_pattern(insurer_name, pattern, DB_PATH)
        return {"insurer_name": insurer_name, "pattern": pattern, "success": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pattern save failed: {exc}") from exc


@app.get("/api/queue")
def get_queue() -> list[dict[str, Any]]:
    queue_df, _ = _ensure_pipeline_state()
    return _records(queue_df, QUEUE_RESPONSE_COLUMNS)


@app.get("/api/rewards")
def get_rewards() -> list[dict[str, Any]]:
    try:
        calculate_payer_rewards(DB_PATH)
        return get_rewards_summary(DB_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rewards calculation failed: {exc}") from exc


@app.get("/api/rewards/{account_name}")
def get_account_reward(account_name: str) -> dict[str, Any]:
    try:
        reward = get_reward_for_account(account_name, DB_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reward lookup failed: {exc}") from exc

    if reward is None:
        raise HTTPException(status_code=404, detail=f"Reward record for '{account_name}' not found")
    return reward


@app.post("/api/rewards/recalculate")
def recalculate_rewards() -> list[dict[str, Any]]:
    try:
        calculate_payer_rewards(DB_PATH)
        _clear_pipeline_cache()
        return get_rewards_summary(DB_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rewards recalculation failed: {exc}") from exc


@app.get("/api/profiles")
def get_profiles() -> list[dict[str, Any]]:
    _, profiles_df = _ensure_pipeline_state()
    return _records(profiles_df, PROFILE_RESPONSE_COLUMNS)


@app.get("/api/behavioral-scorecards")
def get_behavioral_scorecards() -> list[dict[str, Any]]:
    queue_df, profiles_df = _ensure_pipeline_state()
    current_df, historical_df = load_data()
    return build_behavioral_scorecards(queue_df, profiles_df, current_df, historical_df)


@app.get("/api/playbooks/{invoice_id}")
def get_intervention_playbook(invoice_id: str) -> dict[str, Any]:
    row = _get_queue_row(invoice_id)
    _, historical_df = load_data()
    return generate_intervention_playbook(row, historical_df)


@app.get("/api/cfo/forecast")
def get_cfo_forecast() -> dict[str, Any]:
    queue_df, profiles_df = _ensure_pipeline_state()
    _, historical_df = load_data()
    return build_cfo_forecast(queue_df, profiles_df, historical_df)


@app.get("/api/dso/analytics")
def get_dso_analytics() -> dict[str, Any]:
    current_df, historical_df = load_data()
    return build_dso_analytics(current_df, historical_df)


@app.post("/api/cfo/incentives/{invoice_id}/approve")
def approve_cfo_incentive(invoice_id: str, payload: CfoApprovalRequest) -> dict[str, Any]:
    queue_df, profiles_df = _ensure_pipeline_state()
    _, historical_df = load_data()
    forecast = build_cfo_forecast(queue_df, profiles_df, historical_df)
    proposal = next(
        (
            item
            for item in forecast["incentive_approvals"]
            if item["invoice_id"] == invoice_id
        ),
        None,
    )

    if proposal is None:
        raise HTTPException(
            status_code=404,
            detail=f"No CFO incentive proposal found for invoice '{invoice_id}'",
        )

    result = approve_incentive(
        invoice_id=invoice_id,
        account_name=str(proposal["account_name"]),
        discount_percent=float(proposal["discount_percent"]),
        incentive_amount=float(proposal["incentive_amount"]),
        approved_by=payload.approved_by,
    )
    _clear_pipeline_cache()
    return result


@app.get("/api/tasks")
def get_tasks() -> list[dict[str, Any]]:
    return _fetch_open_tasks_direct()


@app.put("/api/tasks/{task_id}")
def put_task(task_id: str, payload: TaskUpdateRequest) -> dict[str, Any]:
    try:
        payload.status = _normalize_task_status(payload.status)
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

    strategy = _strategy_for_row(row)
    recommended_channel = str(strategy["next_channel"])

    # Channel to actually generate the message for:
    # use user's choice if provided, otherwise fall back to strategy recommendation
    logging.info("USER CHANNEL CHOICE: %s | RECOMMENDED: %s", payload.channel, recommended_channel)
    user_channel = payload.channel or strategy["automated_channels"][0]
    _validate_automated_channel(row, user_channel)
    selected_channel = _display_channel(user_channel)
    generator_channel = _channel_for_generator(user_channel)
    reward = get_reward_for_account(str(row["account_name"]), DB_PATH)
    logging.info("Reward lookup for %s: %s", row["account_name"], reward)
    reward_context = (
        {
            "tier": reward["tier"],
            "reward_label": reward["reward_label"],
            "rebate_pct": reward["rebate_pct"],
        }
        if reward and reward.get("tier") in {"Gold", "Silver", "Bronze"}
        else None
    )

    try:
        message = generate_reminder_message(
            row,
            channel=generator_channel,
            approved_incentive=_approved_incentive_for_invoice(str(row["invoice_id"])),
            reward_context=reward_context,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reminder generation failed: {exc}") from exc

    return {
        "invoice_id": str(row["invoice_id"]),
        "channel": selected_channel,
        "recommended_channel": recommended_channel,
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
        clear_playbook_cache(str(row["invoice_id"]))
        task_created = False
        if action.get("create_task"):
            task_id = create_tasks_from_triage(
                invoice_id=str(row["invoice_id"]),
                account_name=str(row["account_name"]),
                triage_result=action,
                aging_days=int(row["aging_days"]),
            )
            task_created = task_id is not None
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
    strategy = _validate_automated_channel(row, payload.channel)

    # Strictly use the channel the user selected — no override
    channel: Channel = _parse_channel(payload.channel)
    allowed_channels: list[Channel] = [
        _parse_channel(channel_name)
        for channel_name in strategy["automated_channels"]
    ]

    try:
        result = dispatch_message(
            invoice_id=payload.customerId,
            account_name=account_name,
            channel=channel,
            message=payload.message,
            allowed_channels=allowed_channels,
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
        clear_playbook_cache(payload.customerId)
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
            "model": MODEL,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a revenue collection assistant for Apex Care Multispeciality Hospital. "
                        "Summarize collection priority clearly and professionally."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Summarize in 2-3 sentences why these accounts are the highest priority in the "
                        "collection queue. Be specific about names, outstanding amounts, aging, and risk factors.\n\n"
                        f"Top queue entries:\n{json.dumps(top5, indent=2)}"
                    ),
                },
            ],
        }
        logging.info("Sending request to Ollama...")
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            headers={"content-type": "application/json"},
            timeout=60,
        )
        logging.info("Ollama status: %s", response.status_code)
        logging.info("Ollama response: %s", response.text[:500])
        response.raise_for_status()
        return {"summary": response.json()["message"]["content"].strip()}
    except Exception as exc:
        logging.error("AI summary failed: %s", exc, exc_info=True)
        return {"summary": "Summary temporarily unavailable. Please try again shortly."}

@app.get("/api/debug/payer-categories")
def debug_payer_categories():
    with _get_conn() as conn:
        rows = conn.execute("SELECT DISTINCT payer_category FROM invoices").fetchall()
    return {"categories": [r["payer_category"] for r in rows]}



@app.get("/api/debug/refresh")
def force_refresh():
    _clear_pipeline_cache()
    return {"status": "cache cleared"}
