"""
AI-powered insurance claim document validator.
Uses OCR to extract text, then Ollama to check for common rejection reasons.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from typing import Any

import requests

from document_ocr import extract_text_from_bytes


DEFAULT_CHECKS = [
    "Discharge Summary",
    "Patient ID Format",
    "Doctor Signature",
    "Medication List",
    "Procedure Codes",
    "Amount vs Pre-Authorization",
    "Diagnosis Codes",
]


def _safe_result(
    *,
    ocr_engine: str = "tesseract",
    summary: str,
    insurer_name: str | None,
    estimated_delay_days: int = 0,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "ocr_engine": ocr_engine,
        "checks": [
            {
                "item": item,
                "status": "warning",
                "note": "Could not complete this check automatically.",
            }
            for item in DEFAULT_CHECKS
        ],
        "verdict": "issues_found",
        "estimated_delay_days": estimated_delay_days,
        "summary": summary,
        "insurer_name": insurer_name,
        "insurer_specific_notes": [],
        "error": error,
    }


def _ensure_patterns_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS insurer_rejection_patterns (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          insurer_name TEXT NOT NULL,
          pattern TEXT NOT NULL,
          occurrence_count INTEGER DEFAULT 1,
          created_at TEXT,
          last_seen_at TEXT,
          UNIQUE(insurer_name, pattern)
        )
        """
    )


def get_rejection_patterns(insurer_name: str, db_path: str) -> list[dict[str, Any]]:
    """Return stored rejection patterns for a specific insurer"""
    normalized = insurer_name.strip()
    if not normalized:
        return []

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        _ensure_patterns_table(conn)
        rows = conn.execute(
            """
            SELECT id, insurer_name, pattern, occurrence_count, created_at, last_seen_at
            FROM insurer_rejection_patterns
            WHERE lower(insurer_name) = lower(?)
            ORDER BY occurrence_count DESC, last_seen_at DESC
            """,
            (normalized,),
        ).fetchall()
    return [dict(row) for row in rows]


def store_rejection_pattern(insurer_name: str, pattern: str, db_path: str) -> None:
    """Store a new rejection pattern for an insurer"""
    normalized_insurer = insurer_name.strip()
    normalized_pattern = pattern.strip()
    if not normalized_insurer or not normalized_pattern:
        return

    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        _ensure_patterns_table(conn)
        conn.execute(
            """
            INSERT INTO insurer_rejection_patterns
              (insurer_name, pattern, occurrence_count, created_at, last_seen_at)
            VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(insurer_name, pattern) DO UPDATE SET
              occurrence_count = occurrence_count + 1,
              last_seen_at = excluded.last_seen_at
            """,
            (normalized_insurer, normalized_pattern, now, now),
        )


def _patterns_section(insurer_name: str | None, patterns: list[dict[str, Any]]) -> str:
    if not insurer_name or not patterns:
        return ""

    pattern_lines = "\n".join(f"- {item['pattern']}" for item in patterns)
    return (
        f"Also check for these known rejection reasons specific to {insurer_name}:\n"
        f"{pattern_lines}\n"
    )


def _extract_json_object(raw: str) -> dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in AI response")
    return json.loads(match.group(0))


def _normalize_ai_result(data: dict[str, Any], ocr_engine: str, insurer_name: str | None) -> dict[str, Any]:
    checks = data.get("checks")
    if not isinstance(checks, list):
        checks = []

    normalized_checks: list[dict[str, str]] = []
    for default_item in DEFAULT_CHECKS:
        source = next((item for item in checks if item.get("item") == default_item), None)
        status = str((source or {}).get("status", "warning")).lower()
        if status not in {"pass", "fail", "warning"}:
            status = "warning"
        normalized_checks.append(
            {
                "item": default_item,
                "status": status,
                "note": str((source or {}).get("note", "")).strip(),
            }
        )

    verdict = str(data.get("verdict", "issues_found")).lower()
    if verdict not in {"ready", "issues_found"}:
        verdict = "issues_found"

    try:
        delay = max(0, int(data.get("estimated_delay_days", 0)))
    except Exception:
        delay = 0

    notes = data.get("insurer_specific_notes", [])
    if not isinstance(notes, list):
        notes = []

    return {
        "ocr_engine": ocr_engine,
        "checks": normalized_checks,
        "verdict": verdict,
        "estimated_delay_days": delay,
        "summary": str(data.get("summary", "Document validation completed.")).strip(),
        "insurer_name": insurer_name,
        "insurer_specific_notes": [str(note).strip() for note in notes if str(note).strip()],
        "error": None,
    }


def _store_new_patterns(result: dict[str, Any], insurer_name: str | None, db_path: str) -> None:
    if not insurer_name:
        return

    for note in result.get("insurer_specific_notes", []):
        store_rejection_pattern(insurer_name, str(note), db_path)

    for check in result.get("checks", []):
        if check.get("status") == "fail" and str(check.get("note", "")).strip():
            store_rejection_pattern(insurer_name, f"{check['item']}: {check['note']}", db_path)


def validate_document(
    file_bytes: bytes,
    filename: str,
    insurer_name: str | None,
    db_path: str,
    ollama_url: str,
    ollama_model: str,
) -> dict[str, Any]:
    """
    1. Extract text via document_ocr.extract_text_from_bytes()
    2. Load insurer-specific rejection patterns from DB if insurer_name provided
    3. Build Ollama validation prompt
    4. Call Ollama /api/chat
    5. Parse structured response
    6. Store any new rejection patterns found
    7. Return validation result
    """
    insurer = insurer_name.strip() if insurer_name and insurer_name.strip() else None

    ocr = extract_text_from_bytes(file_bytes, filename)
    ocr_engine = str(ocr.get("engine") or "tesseract")
    extracted_text = str(ocr.get("text") or "").strip()
    if not ocr.get("success") or len(extracted_text) < 10:
        return _safe_result(
            ocr_engine=ocr_engine,
            summary="Document text could not be extracted clearly enough for validation.",
            insurer_name=insurer,
            error=str(ocr.get("error") or "OCR returned too little text."),
        )

    try:
        patterns = get_rejection_patterns(insurer, db_path) if insurer else []
    except Exception:
        patterns = []

    system_prompt = (
        "You are an expert insurance claim document validator for Indian hospital billing.\n"
        "Your job is to check uploaded claim documents for common rejection reasons before submission.\n"
        "Always respond with valid JSON only. No preamble, no markdown."
    )
    user_prompt = f"""
Analyze this insurance claim document text and check for the following issues.
Respond ONLY with a JSON object in this exact format:
{{
  "checks": [
    {{"item": "Discharge Summary", "status": "pass"|"fail"|"warning", "note": "brief note"}},
    {{"item": "Patient ID Format", "status": "pass"|"fail"|"warning", "note": ""}},
    {{"item": "Doctor Signature", "status": "pass"|"fail"|"warning", "note": ""}},
    {{"item": "Medication List", "status": "pass"|"fail"|"warning", "note": ""}},
    {{"item": "Procedure Codes", "status": "pass"|"fail"|"warning", "note": ""}},
    {{"item": "Amount vs Pre-Authorization", "status": "pass"|"fail"|"warning", "note": ""}},
    {{"item": "Diagnosis Codes", "status": "pass"|"fail"|"warning", "note": ""}}
  ],
  "verdict": "ready"|"issues_found",
  "estimated_delay_days": 0,
  "summary": "one sentence summary",
  "insurer_specific_notes": []
}}

{_patterns_section(insurer, patterns)}
Document text:
{extracted_text[:12000]}
"""

    payload = {
        "model": ollama_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        response = requests.post(
            ollama_url,
            json=payload,
            headers={"content-type": "application/json"},
            timeout=90,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"].strip()
        result = _normalize_ai_result(_extract_json_object(content), ocr_engine, insurer)
        _store_new_patterns(result, insurer, db_path)
        return result
    except Exception as exc:
        return _safe_result(
            ocr_engine=ocr_engine,
            summary="AI validation is temporarily unavailable. Review the extracted document manually before submission.",
            insurer_name=insurer,
            estimated_delay_days=1,
            error=str(exc),
        )
