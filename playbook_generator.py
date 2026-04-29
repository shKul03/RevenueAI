"""
AI intervention playbook generator with cached fallbacks.

This module prefers Claude Sonnet 4.5 for step generation when an Anthropic API
key is available. If the key is missing or the request fails, it falls back to
deterministic, clearly labeled mock playbooks so the UI remains usable.
"""

from __future__ import annotations

from asyncio.log import logger
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

from config import DB_PATH, OLLAMA_PLAYBOOK_MODEL, OLLAMA_URL

OLLAMA_MODEL_NAME = OLLAMA_PLAYBOOK_MODEL
MODEL_NAME = OLLAMA_PLAYBOOK_MODEL
SYSTEM_PROMPT = """
You are a senior hospital revenue-cycle strategist.
Generate a recovery playbook for one overdue invoice.
Return strict JSON with this shape:
{
  "similar_case_basis": "short sentence",
  "steps": [
    {
      "action": "string",
      "channel": "string",
      "timing": "string",
      "estimated_success_probability": 0.0,
      "requires_approval": true,
      "automation_level": "Automated" | "Manual approval",
      "rationale": "string"
    }
  ]
}
Rules:
- Provide 3 to 5 steps.
- Low-intensity reminders can be automated.
- High-intensity steps like discount offers, field visits, or legal notices must require approval.
- Base the sequence on payer type, amount tier, aging bucket, risk, and similar-case evidence.
- Use plain JSON only. No markdown fences.
""".strip()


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


def init_playbook_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS intervention_playbooks (
                invoice_id     TEXT PRIMARY KEY,
                account_name   TEXT NOT NULL,
                model_name     TEXT NOT NULL,
                source_mode    TEXT NOT NULL,
                generated_at   TEXT NOT NULL,
                playbook_json  TEXT NOT NULL
            )
            """
        )


def clear_playbook_cache(invoice_id: str | None = None) -> None:
    init_playbook_db()
    with _get_conn() as conn:
        if invoice_id:
            conn.execute(
                "DELETE FROM intervention_playbooks WHERE invoice_id = ?",
                (invoice_id,),
            )
        else:
            conn.execute("DELETE FROM intervention_playbooks")


def _cached_playbook(invoice_id: str) -> dict[str, Any] | None:
    init_playbook_db()
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT invoice_id, account_name, model_name, source_mode, generated_at, playbook_json
            FROM intervention_playbooks
            WHERE invoice_id = ?
            """,
            (invoice_id,),
        ).fetchone()

    if row is None:
        return None

    playbook = json.loads(row["playbook_json"])
    playbook["invoice_id"] = row["invoice_id"]
    playbook["account_name"] = row["account_name"]
    playbook["model_name"] = row["model_name"]
    playbook["source_mode"] = row["source_mode"]
    playbook["generated_at"] = row["generated_at"]
    return playbook


def _store_playbook(
    invoice_id: str,
    account_name: str,
    playbook: dict[str, Any],
) -> dict[str, Any]:
    init_playbook_db()
    generated_at = datetime.now().isoformat(timespec="seconds")
    source_mode = str(playbook["source_mode"])
    model_name = str(playbook["model_name"])

    stored_payload = {
        "similar_case_basis": playbook["similar_case_basis"],
        "steps": playbook["steps"],
        "approval_summary": playbook["approval_summary"],
    }

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO intervention_playbooks (
                invoice_id, account_name, model_name, source_mode, generated_at, playbook_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(invoice_id) DO UPDATE SET
                account_name = excluded.account_name,
                model_name = excluded.model_name,
                source_mode = excluded.source_mode,
                generated_at = excluded.generated_at,
                playbook_json = excluded.playbook_json
            """,
            (
                invoice_id,
                account_name,
                model_name,
                source_mode,
                generated_at,
                json.dumps(stored_payload),
            ),
        )

    playbook["invoice_id"] = invoice_id
    playbook["account_name"] = account_name
    playbook["generated_at"] = generated_at
    return playbook


def _amount_tier(value: float) -> str:
    if value > 100000:
        return ">INR 1L"
    if value > 50000:
        return "INR 50K-INR 1L"
    if value >= 10000:
        return "INR 10K-INR 50K"
    return "<INR 10K"


def _aging_bucket(days: int) -> str:
    if days >= 60:
        return "60+ days"
    if days >= 45:
        return "45 days"
    return "30 days"


def _similar_case_stats(row: pd.Series, historical_df: pd.DataFrame) -> tuple[dict[str, Any], str]:
    history = historical_df.copy()
    history["invoice_date"] = pd.to_datetime(history["invoice_date"], errors="coerce")
    history["payment_date"] = pd.to_datetime(history["payment_date"], errors="coerce")
    history["amount_tier"] = history["invoice_amount"].fillna(0).astype(float).apply(_amount_tier)
    history["aging_bucket"] = history.get("days_late", pd.Series(dtype=float)).fillna(0).astype(float).apply(
        lambda value: _aging_bucket(int(max(0, value)))
    )

    candidates = history[
        (history["payer_category"] == row.get("payer_category"))
        & (history["amount_tier"] == row.get("amount_tier"))
    ].copy()
    basis = "same payer type and amount tier"

    if candidates.empty:
        candidates = history[history["payer_category"] == row.get("payer_category")].copy()
        basis = "same payer type"
    if candidates.empty:
        candidates = history.copy()
        basis = "global hospital history"

    if candidates.empty:
        return {
            "recovery_rate": 0.55,
            "avg_days_to_pay": 40.0,
            "sample_size": 0,
        }, basis

    paid_mask = candidates["payment_status"].astype(str).str.contains("paid", case=False, na=False)
    candidates["days_to_pay"] = (candidates["payment_date"] - candidates["invoice_date"]).dt.days.clip(lower=1)
    avg_days = float(candidates["days_to_pay"].dropna().mean()) if candidates["days_to_pay"].notna().any() else 40.0

    return {
        "recovery_rate": float(paid_mask.mean()) if len(candidates) else 0.55,
        "avg_days_to_pay": avg_days,
        "sample_size": int(len(candidates)),
    }, basis


def _base_probability(row: pd.Series, similar_cases: dict[str, Any]) -> float:
    probability = float(similar_cases["recovery_rate"])
    risk_label = str(row.get("risk_label", "")).lower()
    aging_days = int(row.get("aging_days", 0) or 0)
    outstanding = float(row.get("outstanding", 0) or 0)

    if "high" in risk_label:
        probability -= 0.18
    elif "watch" in risk_label:
        probability -= 0.08
    else:
        probability += 0.05

    if aging_days >= 60:
        probability -= 0.12
    elif aging_days >= 45:
        probability -= 0.06

    if outstanding > 100000:
        probability -= 0.05

    return float(np.clip(probability, 0.18, 0.88))


def _step(
    action: str,
    channel: str,
    timing: str,
    probability: float,
    requires_approval: bool,
    rationale: str,
) -> dict[str, Any]:
    return {
        "action": action,
        "channel": channel,
        "timing": timing,
        "estimated_success_probability": round(float(np.clip(probability, 0.05, 0.95)), 2),
        "requires_approval": requires_approval,
        "automation_level": "Manual approval" if requires_approval else "Automated",
        "rationale": rationale,
    }


def _fallback_playbook(row: pd.Series, historical_df: pd.DataFrame) -> dict[str, Any]:
    similar_cases, basis = _similar_case_stats(row, historical_df)
    base_probability = _base_probability(row, similar_cases)
    outstanding = float(row.get("outstanding", 0) or 0)
    automated_channels = row.get("automated_channels", ["Email"])
    first_channel = automated_channels[0] if isinstance(automated_channels, list) and automated_channels else "Email"

    steps = [
        _step(
            action="Send payer-specific reminder with invoice facts and commitment CTA",
            channel=str(first_channel),
            timing="Today",
            probability=base_probability,
            requires_approval=False,
            rationale="Start with the least intensive action aligned to the current reminder strategy.",
        ),
        _step(
            action="Call billing contact to confirm payment blocker and timeline",
            channel="Phone Call",
            timing="In 2 business days if no response",
            probability=base_probability - 0.08,
            requires_approval=False,
            rationale="Direct calls perform better once an invoice is already overdue and reminders are ignored.",
        ),
    ]

    if outstanding > 50000:
        steps.append(
            _step(
                action="Review incentive or structured settlement option",
                channel="Finance Review",
                timing="After call outcome is logged",
                probability=base_probability - 0.03,
                requires_approval=True,
                rationale="High-value balances benefit from a negotiated option, but finance approval is required.",
            )
        )

    if outstanding > 100000 or int(row.get("aging_days", 0) or 0) >= 60:
        steps.append(
            _step(
                action="Schedule field visit or executive escalation",
                channel="Field Visit",
                timing="Within 5 business days if balance remains unresolved",
                probability=base_probability - 0.12,
                requires_approval=True,
                rationale="Severely aged or high-value balances need a higher-intensity recovery step.",
            )
        )
    else:
        steps.append(
            _step(
                action="Escalate to dispute or documentation review",
                channel="Finance Ops",
                timing="Within 3 business days if payer contests the claim",
                probability=base_probability - 0.1,
                requires_approval=True,
                rationale="Manual review is needed before moving beyond standard reminder motions.",
            )
        )

    manual_steps = sum(1 for step in steps if step["requires_approval"])
    return {
        "model_name": MODEL_NAME,
        "source_mode": "Mocked AI fallback",
        "similar_case_basis": (
            f"Based on {basis} with {similar_cases['sample_size']} comparable invoice(s) and "
            f"{similar_cases['avg_days_to_pay']:.1f} average days to pay."
        ),
        "steps": steps,
        "approval_summary": {
            "automated_steps": len(steps) - manual_steps,
            "manual_steps": manual_steps,
        },
    }


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```", 2)[1]
        cleaned = cleaned.replace("json", "", 1).strip()
    return json.loads(cleaned)


def _ollama_playbook(row: pd.Series, historical_df: pd.DataFrame) -> dict[str, Any]:
    similar_cases, basis = _similar_case_stats(row, historical_df)
    logger.info(f"Generating playbook for invoice {row['invoice_id']} using Ollama with similar case basis: {basis}")
    user_prompt = (
        "Generate an intervention playbook for this overdue hospital invoice.\n"
        "Return ONLY valid JSON.\n"
        f"Account: {row['account_name']}\n"
        f"Payer category: {row.get('payer_category', 'Unknown')}\n"
        f"Invoice ID: {row['invoice_id']}\n"
        f"Outstanding: INR {float(row.get('outstanding', 0) or 0):,.0f}\n"
        f"Amount tier: {row.get('amount_tier', _amount_tier(float(row.get('outstanding', 0) or 0)))}\n"
        f"Aging days: {int(row.get('aging_days', 0) or 0)}\n"
        f"Aging bucket: {_aging_bucket(int(row.get('aging_days', 0) or 0))}\n"
        f"Risk label: {row.get('risk_label', 'Unknown')}\n"
        f"Reminder strategy: {row.get('reminder_strategy', 'Standard follow-up')}\n"
        f"Automated channels available: {', '.join(row.get('automated_channels', ['Email']))}\n"
        f"Next action currently suggested: {row.get('next_action', 'Follow up for payment confirmation')}\n"
        f"Similar case basis: {basis}\n"
        f"Similar case recovery rate: {similar_cases['recovery_rate']:.2f}\n"
        f"Similar case average days to pay: {similar_cases['avg_days_to_pay']:.1f}\n"
        f"Similar case sample size: {similar_cases['sample_size']}\n"
    )

    payload = {
        "model": OLLAMA_MODEL_NAME,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.2,
            "num_predict": 900,
        },
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120,
    )
    response.raise_for_status()

    response_payload = response.json()
    text = response_payload.get("message", {}).get("content", "")

    parsed = _extract_json(text)
    steps = parsed.get("steps", [])
    manual_steps = sum(1 for step in steps if step.get("requires_approval"))

    return {
        "model_name": OLLAMA_MODEL_NAME,
        "source_mode": "Ollama",
        "similar_case_basis": parsed.get(
            "similar_case_basis",
            f"Based on {basis} with {similar_cases['sample_size']} comparable invoice(s).",
        ),
        "steps": steps,
        "approval_summary": {
            "automated_steps": len(steps) - manual_steps,
            "manual_steps": manual_steps,
        },
    }
def generate_intervention_playbook(
    row: pd.Series,
    historical_df: pd.DataFrame,
    force_refresh: bool = False,
) -> dict[str, Any]:
    invoice_id = str(row["invoice_id"])
    account_name = str(row["account_name"])
    logger.info("Inside generate_intervention_playbook")
    if not force_refresh:
        logger.info(f"Checking cache for invoice {invoice_id}")
        cached = _cached_playbook(invoice_id)
        if cached is not None:
            return cached

    try:
        logger.info(f"No cache found for invoice {invoice_id}, generating new playbook using Ollama.")
        playbook = _ollama_playbook(row, historical_df)
    except Exception as e:
        logger.warning(f"Ollama playbook generation failed for invoice {invoice_id}, falling back to mock playbook. Error: {str(e)}")
        playbook = _fallback_playbook(row, historical_df)

    return _store_playbook(invoice_id, account_name, playbook)
