import os

from dotenv import load_dotenv


load_dotenv()


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


DB_PATH = _env("DB_PATH")
FALLBACK_XLSX = _env("FALLBACK_XLSX")
MODEL = _env("OLLAMA_MODEL")
OLLAMA_URL = _env("OLLAMA_CHAT_URL")
OLLAMA_GENERATE_URL = _env("OLLAMA_GENERATE_URL")
OLLAMA_PLAYBOOK_MODEL = _env("OLLAMA_PLAYBOOK_MODEL")
ANTHROPIC_URL = _env("ANTHROPIC_URL")
ANTHROPIC_MODEL = _env("ANTHROPIC_MODEL")
GMAIL_SMTP_HOST = _env("GMAIL_SMTP_HOST")
GMAIL_SMTP_PORT = int(_env("GMAIL_SMTP_PORT"))
GMAIL_FROM_NAME = _env("GMAIL_FROM_NAME")
DEFAULT_PHONE_COUNTRY_CODE = _env("DEFAULT_PHONE_COUNTRY_CODE")
META_GRAPH_BASE_URL = _env("META_GRAPH_BASE_URL")
META_WHATSAPP_API_VERSION = _env("META_WHATSAPP_API_VERSION")
DEFAULT_CONTACT_EMAIL = _env("DEFAULT_CONTACT_EMAIL")
DEFAULT_CONTACT_PHONE = _env("DEFAULT_CONTACT_PHONE")
DEFAULT_CONTACT_WHATSAPP = _env("DEFAULT_CONTACT_WHATSAPP")

"""
# 1. Full pipeline without AI
python main.py --no-ai

# 2. Standalone AI modules
python message_generator.py
python response_triage.py

# 3. Task management standalone
python task_management.py

# 4. Interactions standalone
python interactions.py

# 5. Full pipeline with AI (top 3 messages to keep it fast)
python main.py --top 3
"""
