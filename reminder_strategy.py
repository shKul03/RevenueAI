"""
Reminder strategy helpers for amount-tiered collection workflows.
"""

from __future__ import annotations

from typing import Any


LOW_TOUCH_LIMIT = 10_000
HIGH_VALUE_LIMIT = 50_000
CFO_ALERT_LIMIT = 100_000


def _is_high_risk(
    risk_label: str,
    risk_score: float | None = None,
    defaulter_flag: bool | None = None,
) -> bool:
    if defaulter_flag is not None:
        return bool(defaulter_flag)

    normalized = (risk_label or "").strip().lower()
    return (
        (risk_score or 0) >= 50
        or "high" in normalized
        or "default" in normalized
        or "chronic" in normalized
    )


def get_amount_tier(outstanding: float) -> str:
    if outstanding > CFO_ALERT_LIMIT:
        return ">₹1L"
    if outstanding > HIGH_VALUE_LIMIT:
        return "₹50K–₹1L"
    if outstanding >= LOW_TOUCH_LIMIT:
        return "₹10K–₹50K"
    return "<₹10K"


def build_strategy_context(
    *,
    outstanding: float,
    aging_days: int,
    risk_label: str,
    risk_score: float | None = None,
    defaulter_flag: bool | None = None,
    reminders_sent: int = 0,
) -> dict[str, Any]:
    amount_tier = get_amount_tier(outstanding)

    if outstanding < LOW_TOUCH_LIMIT:
        strategy_name = "Bulk Generic"
        reminder_style = "bulk-generic"
        max_reminders = 2
        escalation_threshold_days = 90
        wait_days = 14
        automated_channels = ["Email", "WhatsApp"]
        allowed_channels = ["Email", "WhatsApp"]
        step_sequence = ["Email", "WhatsApp"]
        playbook_steps = [
            "Bulk email reminder",
            "Bulk WhatsApp reminder",
        ]
        manager_involvement = False
    elif outstanding <= HIGH_VALUE_LIMIT:
        strategy_name = "Personalized Outreach"
        reminder_style = "personalized"
        max_reminders = 4
        escalation_threshold_days = 60
        wait_days = 10
        automated_channels = ["Email", "WhatsApp"]
        allowed_channels = ["Email", "WhatsApp", "Phone Call"]
        step_sequence = ["Email", "WhatsApp", "Phone Call", "Email"]
        playbook_steps = [
            "Personalized email reminder",
            "WhatsApp follow-up",
            "Phone call follow-up",
            "Final personalized email",
        ]
        manager_involvement = False
    else:
        strategy_name = "Executive Playbook"
        reminder_style = "executive-playbook"
        max_reminders = 4
        escalation_threshold_days = 45
        wait_days = 7
        automated_channels = ["Email"]
        allowed_channels = ["Email", "Phone Call", "Discount Offer", "Field Visit"]
        step_sequence = ["Email", "Phone Call", "Discount Offer", "Field Visit"]
        playbook_steps = [
            "Executive email outreach",
            "Finance manager phone call",
            "Discount offer review",
            "Field visit escalation",
        ]
        manager_involvement = True

    high_risk = _is_high_risk(risk_label, risk_score=risk_score, defaulter_flag=defaulter_flag)
    cfo_notification_required = outstanding > CFO_ALERT_LIMIT and aging_days >= 60
    escalation_required = aging_days >= escalation_threshold_days
    reminder_limit_reached = reminders_sent >= max_reminders
    vip_queue_eligible = outstanding > HIGH_VALUE_LIMIT and high_risk and aging_days >= 60

    if escalation_required:
        next_action = "CFO review required" if cfo_notification_required else "Collections escalation review"
        next_channel = "CFO Review" if cfo_notification_required else "Manager Review"
    elif reminder_limit_reached:
        next_action = "Reminder limit reached. Move to escalation review."
        next_channel = "Escalation Review"
    else:
        step_index = min(reminders_sent, len(step_sequence) - 1)
        next_action = playbook_steps[step_index]
        next_channel = step_sequence[step_index]

    return {
        "amount_tier": amount_tier,
        "reminder_strategy": strategy_name,
        "reminder_style": reminder_style,
        "max_reminders": max_reminders,
        "reminders_sent": reminders_sent,
        "reminder_limit_reached": reminder_limit_reached,
        "escalation_threshold_days": escalation_threshold_days,
        "escalation_required": escalation_required,
        "manager_involvement": manager_involvement,
        "cfo_notification_required": cfo_notification_required,
        "vip_queue_eligible": vip_queue_eligible,
        "automated_channels": automated_channels,
        "allowed_channels": allowed_channels,
        "step_sequence": step_sequence,
        "playbook_steps": playbook_steps,
        "outreach_wait_days": wait_days,
        "next_action": next_action,
        "next_channel": next_channel,
        "high_risk": high_risk,
        "high_value_flag": outstanding > HIGH_VALUE_LIMIT,
        "over_one_lakh_flag": outstanding > CFO_ALERT_LIMIT,
    }
