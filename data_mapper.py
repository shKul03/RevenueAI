"""
Universal Excel/CSV ingestion with AI-assisted column mapping.

The mapper prefers Claude Sonnet 4.5 when an Anthropic key is available and
falls back to deterministic heuristics otherwise, so the upload preview remains
usable in offline or restricted environments.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import pandas as pd
import requests


DB_PATH = "revenue_poc.db"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
MODEL_NAME = "claude-sonnet-4-5"
INTERNAL_FIELDS = [
    "invoice_id",
    "payer_category",
    "account_name",
    "patient_name",
    "location",
    "invoice_date",
    "due_date",
    "invoice_amount",
    "amount_paid",
    "payment_status",
    "payment_date",
]
REQUIRED_FIELDS = [
    "invoice_id",
    "payer_category",
    "account_name",
    "invoice_date",
    "due_date",
    "invoice_amount",
]
SPECIAL_FIELDS = ["outstanding_amount"]
FIELD_ALIASES = {
    "invoice_id": ["invoice", "invoiceid", "invoice_number", "invoice no", "bill no", "bill number", "claim id"],
    "payer_category": ["payer category", "payer type", "segment", "category", "client type"],
    "account_name": ["account", "vendor", "payer", "company", "corporate", "insurance", "insurer", "organization"],
    "patient_name": ["patient", "pt", "member", "beneficiary"],
    "location": ["location", "branch", "hospital", "site", "city"],
    "invoice_date": ["invoice date", "bill date", "raised date", "date of invoice"],
    "due_date": ["due date", "payment due", "expected date"],
    "invoice_amount": ["invoice amount", "bill amount", "claim amount", "gross amount", "total amount", "amount"],
    "amount_paid": ["amount paid", "paid amount", "payment received", "collected amount", "received amount"],
    "payment_status": ["payment status", "status", "collection status"],
    "payment_date": ["payment date", "paid date", "receipt date", "collection date"],
    "outstanding_amount": ["outstanding", "balance", "amount due", "amt due", "due amount", "pending amount"],
}
SYSTEM_PROMPT = """
You map arbitrary hospital revenue-cycle spreadsheet columns to the platform schema.
Return strict JSON with this shape:
{
  "mapping": {
    "Source Column": "target_field"
  }
}
Allowed target_field values:
invoice_id, payer_category, account_name, patient_name, location,
invoice_date, due_date, invoice_amount, amount_paid, payment_status,
payment_date, outstanding_amount, ignore
Map each input column to the best target or "ignore".
Return JSON only.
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


def init_ingestion_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingestion_previews (
                preview_id     TEXT PRIMARY KEY,
                filename       TEXT NOT NULL,
                source_mode    TEXT NOT NULL,
                mapping_json   TEXT NOT NULL,
                rows_json      TEXT NOT NULL,
                summary_json   TEXT NOT NULL,
                issues_json    TEXT NOT NULL,
                created_at     TEXT NOT NULL
            )
            """
        )


def _normalize_name(value: str) -> str:
    return "".join(char for char in value.lower().strip() if char.isalnum())


def _read_upload(file_bytes: bytes, filename: str) -> pd.DataFrame:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "csv":
      return pd.read_csv(io.BytesIO(file_bytes))
    if suffix in {"xlsx", "xls"}:
      return pd.read_excel(io.BytesIO(file_bytes))
    raise ValueError("Unsupported file type. Upload CSV or Excel.")


def _heuristic_mapping(columns: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    normalized_aliases = {
        target: [_normalize_name(alias) for alias in aliases]
        for target, aliases in FIELD_ALIASES.items()
    }

    for column in columns:
        normalized_column = _normalize_name(column)
        chosen = "ignore"
        best_score = -1
        for target, aliases in normalized_aliases.items():
            score = 0
            for alias in aliases:
                if alias == normalized_column:
                    score = max(score, 4)
                elif alias and alias in normalized_column:
                    score = max(score, 2)
                elif normalized_column and normalized_column in alias:
                    score = max(score, 1)
            if score > best_score:
                best_score = score
                chosen = target
        mapping[column] = chosen if best_score > 0 else "ignore"

    return mapping


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```", 2)[1]
        cleaned = cleaned.replace("json", "", 1).strip()
    return json.loads(cleaned)


def _claude_mapping(columns: list[str], sample_rows: list[dict[str, Any]]) -> dict[str, str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    payload = {
        "model": MODEL_NAME,
        "max_tokens": 700,
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Columns: {json.dumps(columns)}\n"
                    f"Sample rows: {json.dumps(sample_rows, default=str)}"
                ),
            }
        ],
    }
    response = requests.post(
        ANTHROPIC_URL,
        json=payload,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        timeout=60,
    )
    response.raise_for_status()
    response_payload = response.json()
    text = "".join(
        block.get("text", "")
        for block in response_payload.get("content", [])
        if block.get("type") == "text"
    )
    mapping = _extract_json(text).get("mapping", {})
    return {column: str(mapping.get(column, "ignore")) for column in columns}


def _suggest_mapping(df: pd.DataFrame) -> tuple[dict[str, str], str]:
    columns = [str(column) for column in df.columns]
    sample_rows = df.head(3).fillna("").to_dict(orient="records")
    heuristic = _heuristic_mapping(columns)

    try:
        ai_mapping = _claude_mapping(columns, sample_rows)
        mapping = {
            column: ai_mapping.get(column, heuristic.get(column, "ignore"))
            for column in columns
        }
        return mapping, "Claude"
    except Exception:
        return heuristic, "Heuristic fallback"


def _serialize_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    serializable = df.copy()
    for column in serializable.columns:
        if pd.api.types.is_datetime64_any_dtype(serializable[column]):
            serializable[column] = serializable[column].dt.strftime("%Y-%m-%d")
        serializable[column] = serializable[column].where(serializable[column].notna(), None)
    return serializable.to_dict(orient="records")


def _apply_mapping(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    standardized = pd.DataFrame(index=df.index)

    for target_field in INTERNAL_FIELDS + SPECIAL_FIELDS:
        source_columns = [source for source, target in mapping.items() if target == target_field]
        if not source_columns:
            continue
        standardized[target_field] = df[source_columns[0]]

    for field in INTERNAL_FIELDS:
        if field not in standardized.columns:
            standardized[field] = None

    standardized["invoice_amount"] = pd.to_numeric(standardized["invoice_amount"], errors="coerce")
    standardized["amount_paid"] = pd.to_numeric(standardized["amount_paid"], errors="coerce")
    standardized["outstanding_amount"] = pd.to_numeric(
        standardized.get("outstanding_amount"),
        errors="coerce",
    )

    if standardized["invoice_amount"].isna().all() and standardized["outstanding_amount"].notna().any():
        standardized["invoice_amount"] = standardized["outstanding_amount"]

    if standardized["amount_paid"].isna().all() and standardized["outstanding_amount"].notna().any():
        standardized["amount_paid"] = (standardized["invoice_amount"] - standardized["outstanding_amount"]).clip(lower=0)

    standardized["amount_paid"] = standardized["amount_paid"].fillna(0)

    for field in ["invoice_date", "due_date", "payment_date"]:
        standardized[field] = pd.to_datetime(standardized[field], errors="coerce")

    standardized["payer_category"] = standardized["payer_category"].astype(str).str.strip().str.upper()
    standardized["payment_status"] = standardized["payment_status"].fillna("")
    standardized["payment_status"] = standardized.apply(
        lambda row: row["payment_status"]
        or (
            "Paid"
            if float(row["amount_paid"] or 0) >= float(row["invoice_amount"] or 0)
            else "Partially Paid"
            if float(row["amount_paid"] or 0) > 0
            else "Unpaid"
        ),
        axis=1,
    )

    return standardized[INTERNAL_FIELDS]


def _issue_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, int]]:
    rows = df.copy()
    rows["issue_list"] = [[] for _ in range(len(rows))]

    for field in REQUIRED_FIELDS:
        missing_mask = rows[field].isna() | (rows[field].astype(str).str.strip() == "")
        rows.loc[missing_mask, "issue_list"] = rows.loc[missing_mask, "issue_list"].apply(
            lambda issues, field_name=field: issues + [f"Missing {field_name}"]
        )

    for field in ["invoice_date", "due_date"]:
        invalid_mask = rows[field].isna()
        rows.loc[invalid_mask, "issue_list"] = rows.loc[invalid_mask, "issue_list"].apply(
            lambda issues, field_name=field: issues + [f"Invalid {field_name}"]
        )

    within_upload_duplicates = rows["invoice_id"].duplicated(keep=False) & rows["invoice_id"].notna()
    rows.loc[within_upload_duplicates, "issue_list"] = rows.loc[within_upload_duplicates, "issue_list"].apply(
        lambda issues: issues + ["Duplicate invoice_id within upload"]
    )

    existing_ids: set[str] = set()
    with _get_conn() as conn:
        existing_rows = conn.execute("SELECT invoice_id FROM invoices").fetchall()
        existing_ids = {str(row["invoice_id"]) for row in existing_rows}

    existing_duplicates = rows["invoice_id"].astype(str).isin(existing_ids)
    rows.loc[existing_duplicates, "issue_list"] = rows.loc[existing_duplicates, "issue_list"].apply(
        lambda issues: issues + ["Invoice already exists in system"]
    )

    rows["is_valid"] = rows["issue_list"].apply(lambda issues: len(issues) == 0)
    issues = []
    for index, row in rows[~rows["is_valid"]].head(25).iterrows():
        issues.append({
            "row_number": int(index) + 2,
            "invoice_id": row.get("invoice_id"),
            "issues": row["issue_list"],
        })

    summary = {
        "total_rows": int(len(rows)),
        "valid_rows": int(rows["is_valid"].sum()),
        "invalid_rows": int((~rows["is_valid"]).sum()),
        "duplicate_rows": int(within_upload_duplicates.sum()),
        "existing_duplicates": int(existing_duplicates.sum()),
    }
    return rows, issues, summary


def create_ingestion_preview(file_bytes: bytes, filename: str) -> dict[str, Any]:
    init_ingestion_db()
    raw_df = _read_upload(file_bytes, filename)
    raw_df.columns = [str(column).strip() for column in raw_df.columns]
    mapping, source_mode = _suggest_mapping(raw_df)
    standardized = _apply_mapping(raw_df, mapping)
    analyzed_rows, issues, summary = _issue_summary(standardized)

    preview_id = f"preview-{uuid.uuid4().hex[:10]}"
    preview_rows = _serialize_records(analyzed_rows.head(8).drop(columns=["issue_list"]))
    stored_rows = _serialize_records(analyzed_rows.drop(columns=["issue_list"]))
    created_at = datetime.now().isoformat(timespec="seconds")

    payload = {
        "preview_id": preview_id,
        "filename": filename,
        "source_mode": source_mode,
        "mapping": mapping,
        "preview_rows": preview_rows,
        "summary": summary,
        "issues": issues,
        "required_fields": REQUIRED_FIELDS,
    }

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO ingestion_previews (
                preview_id, filename, source_mode, mapping_json, rows_json,
                summary_json, issues_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                preview_id,
                filename,
                source_mode,
                json.dumps(mapping),
                json.dumps(stored_rows),
                json.dumps(summary),
                json.dumps(issues),
                created_at,
            ),
        )

    return payload


def confirm_ingestion_preview(preview_id: str) -> dict[str, Any]:
    init_ingestion_db()
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT filename, source_mode, rows_json, summary_json
            FROM ingestion_previews
            WHERE preview_id = ?
            """,
            (preview_id,),
        ).fetchone()

        if row is None:
            raise ValueError(f"Preview '{preview_id}' not found")

        rows = json.loads(row["rows_json"])
        summary = json.loads(row["summary_json"])
        valid_rows = [record for record in rows if record.get("is_valid")]

        imported = 0
        for record in valid_rows:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO invoices (
                    invoice_id, payer_category, account_name, patient_name, location,
                    invoice_date, due_date, invoice_amount, amount_paid,
                    payment_status, payment_date
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.get("invoice_id"),
                    str(record.get("payer_category") or "").strip().upper(),
                    record.get("account_name"),
                    record.get("patient_name"),
                    record.get("location"),
                    record.get("invoice_date"),
                    record.get("due_date"),
                    float(record.get("invoice_amount") or 0),
                    float(record.get("amount_paid") or 0),
                    record.get("payment_status") or "Unpaid",
                    record.get("payment_date"),
                ),
            )
            if cursor.rowcount:
                imported += 1

    return {
        "preview_id": preview_id,
        "filename": row["filename"],
        "source_mode": row["source_mode"],
        "imported_rows": imported,
        "skipped_rows": int(summary["total_rows"]) - imported,
        "valid_rows": int(summary["valid_rows"]),
        "invalid_rows": int(summary["invalid_rows"]),
    }
