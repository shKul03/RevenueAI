"""
dispatch.py — Smart Revenue Collector
Handles outbound message delivery via Email (Gmail SMTP), SMS (Twilio), and WhatsApp (Meta Cloud API).
Supports a fallback chain: if the preferred channel fails, it tries the next best option.
"""

from __future__ import annotations

import logging
import os
import smtplib
import ssl
from dataclasses import dataclass
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Literal

from dotenv import load_dotenv
from config import (
    DB_PATH,
    DEFAULT_PHONE_COUNTRY_CODE,
    GMAIL_FROM_NAME,
    GMAIL_SMTP_HOST,
    GMAIL_SMTP_PORT,
    META_GRAPH_BASE_URL,
    META_WHATSAPP_API_VERSION,
)

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

Channel = Literal["email", "sms", "whatsapp"]

# Fallback order for each primary channel
FALLBACK_CHAIN: dict[Channel, list[Channel]] = {
    "whatsapp": ["whatsapp", "sms", "email"],
    "sms":      ["sms", "whatsapp", "email"],
    "email":    ["email", "sms", "whatsapp"],
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class DispatchResult:
    success: bool
    channel_used: Channel
    attempted_channels: list[Channel]
    message_sid: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Gmail SMTP Email Sender
# ---------------------------------------------------------------------------

def _send_email(to_email: str, message: str, account_name: str) -> str:
    """Send email via Gmail SMTP. Returns a message ID string on success, raises on failure."""
    gmail_user     = os.getenv("GMAIL_USER")
    gmail_password = os.getenv("GMAIL_APP_PASSWORD")
    from_name      = os.getenv("GMAIL_FROM_NAME", GMAIL_FROM_NAME)

    if not gmail_user:
        raise EnvironmentError("GMAIL_USER is not set in .env")
    if not gmail_password:
        raise EnvironmentError("GMAIL_APP_PASSWORD is not set in .env")

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Payment Reminder — {account_name}"
    msg["From"]    = f"{from_name} <{gmail_user}>"
    msg["To"]      = to_email

    # Plain-text body
    msg.attach(MIMEText(message, "plain"))

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL(GMAIL_SMTP_HOST, GMAIL_SMTP_PORT, context=context) as smtp:
        smtp.login(gmail_user, gmail_password)
        smtp.sendmail(gmail_user, to_email, msg.as_string())

    message_id = f"gmail-{account_name.replace(' ', '_')}-sent"
    logger.info("✅ Email sent to %s via Gmail SMTP", to_email)
    return message_id


# ---------------------------------------------------------------------------
# Twilio SMS Sender
# ---------------------------------------------------------------------------

def _send_sms(to_phone: str, message: str) -> str:
    """Send SMS via Twilio. Returns message SID on success, raises on failure."""
    account_sid  = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token   = os.getenv("TWILIO_AUTH_TOKEN")
    from_number  = os.getenv("TWILIO_PHONE_NUMBER")

    if not all([account_sid, auth_token, from_number]):
        raise EnvironmentError(
            "TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and TWILIO_PHONE_NUMBER must all be set in .env"
        )

    from twilio.rest import Client

    # Ensure E.164 format
    if not to_phone.startswith("+"):
        to_phone = DEFAULT_PHONE_COUNTRY_CODE + to_phone.lstrip("0")

    print("FINAL TO PHONE:", to_phone)
    
    client = Client(account_sid, auth_token)
    msg = client.messages.create(
        body=message,
        from_=from_number,
        to=to_phone,
    )

    logger.info("✅ SMS sent to %s via Twilio (sid=%s)", to_phone, msg.sid)
    return msg.sid


# ---------------------------------------------------------------------------
# Meta WhatsApp Cloud API Sender
# ---------------------------------------------------------------------------

def _send_whatsapp(to_phone: str, message: str, template_params: list[str] | None = None) -> str:
    """
    Send WhatsApp message via Meta Cloud API.
    Uses 'text' message type for messages within 24h window.
    For cold outreach set META_WHATSAPP_TEMPLATE_NAME in .env to use a pre-approved template.
    """
    access_token    = os.getenv("WHATSAPP_ACCESS_TOKEN")
    phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
    template_name   = os.getenv("META_WHATSAPP_TEMPLATE_NAME", "")
    api_version     = os.getenv("META_WHATSAPP_API_VERSION", META_WHATSAPP_API_VERSION)

    if not access_token:
        raise EnvironmentError("WHATSAPP_ACCESS_TOKEN is not set in .env")
    if not phone_number_id:
        raise EnvironmentError("WHATSAPP_PHONE_NUMBER_ID is not set in .env")

    import httpx

    # Ensure E.164 format
    if not to_phone.startswith("+"):
        to_phone = DEFAULT_PHONE_COUNTRY_CODE + to_phone.lstrip("0")
    to_phone_clean = to_phone.lstrip("+")  # Meta expects no '+' prefix

    url = f"{META_GRAPH_BASE_URL}/{api_version}/{phone_number_id}/messages"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }

    if template_name:
        params = template_params if template_params else [message]
        payload = {
            "messaging_product": "whatsapp",
            "to": to_phone_clean,
            "type": "template",
            "template": {
                "name": template_name,
                "language": {"code": "en"},
                "components": [
                    {
                        "type": "body",
                        "parameters": [{"type": "text", "text": p} for p in params],
                    }
                ],
            },
        }
    else:
        # Free-form text — only works within 24h of a payer-initiated message
        payload = {
            "messaging_product": "whatsapp",
            "to": to_phone_clean,
            "type": "text",
            "text": {"body": message},
        }

    with httpx.Client(timeout=15) as client:
        response = client.post(url, headers=headers, json=payload)

    if response.status_code != 200:
        raise RuntimeError(
            f"Meta WhatsApp API returned {response.status_code}: {response.text}"
        )

    data = response.json()
    message_id = data.get("messages", [{}])[0].get("id", "unknown")
    logger.info("✅ WhatsApp sent to %s via Meta (id=%s)", to_phone, message_id)
    return message_id


# ---------------------------------------------------------------------------
# Contact resolver
# ---------------------------------------------------------------------------

def _resolve_contact(invoice_id: str, account_name: str) -> dict:
    """Look up payer contact details from payer_contacts table."""
    import sqlite3
    db_path = os.getenv("DB_PATH", DB_PATH)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT email, phone, whatsapp_phone FROM payer_contacts WHERE account_name = ?",
            (account_name,),
        ).fetchone()
    if row is None:
        raise ValueError(
            f"No contact record found for account '{account_name}' (invoice {invoice_id}). "
            "Run reseed_contacts.py to sync contact data from invoices."
        )
    return dict(row)


# ---------------------------------------------------------------------------
# Core dispatcher with fallback chain
# ---------------------------------------------------------------------------

def dispatch_message(
    invoice_id: str,
    account_name: str,
    channel: Channel,
    message: str,
    template_params: list[str] | None = None,
    allowed_channels: list[Channel] | None = None,
) -> DispatchResult:
    """
    Attempt to send a message on the preferred channel.
    Falls back through the chain if a channel fails.

    Args:
        invoice_id:      Invoice identifier (for logging/error context).
        account_name:    Payer name — used to resolve contact details.
        channel:         Preferred channel: 'email', 'sms', or 'whatsapp'.
        message:         Final message text (already edited by user).
        template_params: Optional WhatsApp template parameters.

    Returns:
        DispatchResult with success flag, channel used, and any error.
    """
    contact = _resolve_contact(invoice_id, account_name)
    chain = FALLBACK_CHAIN.get(channel, FALLBACK_CHAIN["email"])
    if allowed_channels is not None:
        allowed = set(allowed_channels)
        chain = [candidate for candidate in chain if candidate in allowed]
        if not chain:
            return DispatchResult(
                success=False,
                channel_used=channel,
                attempted_channels=[],
                error="No allowed automated channels remain after applying the reminder strategy.",
            )
    attempted: list[Channel] = []
    last_error: str = ""

    for attempt_channel in chain:
        attempted.append(attempt_channel)
        try:
            sid: str | None = None

            if attempt_channel == "email":
                email = contact.get("email")
                if not email:
                    raise ValueError(f"No email address on record for '{account_name}'")
                sid = _send_email(email, message, account_name)

            elif attempt_channel == "sms":
                phone = contact.get("phone")
                if not phone:
                    raise ValueError(f"No phone number on record for '{account_name}'")
                sid = _send_sms(phone, message)

            elif attempt_channel == "whatsapp":
                wa_phone = contact.get("whatsapp_phone") or contact.get("phone")
                if not wa_phone:
                    raise ValueError(f"No WhatsApp/phone number on record for '{account_name}'")
                sid = _send_whatsapp(wa_phone, message, template_params)

            # Success
            print(f"✅ SUCCESS via {attempt_channel} sid={sid}")  # add this
            logger.info(
                "✅ Dispatch SUCCESS via %s for invoice %s (sid=%s)",
                attempt_channel, invoice_id, sid,
            )
            return DispatchResult(
                success=True,
                channel_used=attempt_channel,
                attempted_channels=attempted,
                message_sid=sid,
            )

        except Exception as exc:
            last_error = str(exc)
            print(f"❌ CHANNEL {attempt_channel} FAILED: {exc}")
            logger.warning(
                "❌ Dispatch via %s failed for invoice %s: %s — trying next channel",
                attempt_channel,
                invoice_id,
                exc,
            )
            continue

    # All channels exhausted
    logger.error(
        "💥 All channels failed for invoice %s. Last error: %s", invoice_id, last_error
    )
    return DispatchResult(
        success=False,
        channel_used=channel,
        attempted_channels=attempted,
        error=last_error,
    )

# if __name__ == "__main__":
#     print("Running SMS test...")
#     result = _send_sms("8007733622", "Hello Minnie 👋 SMS test")
#     print("Result:", result)
