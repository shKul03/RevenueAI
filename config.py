MODEL = "llama3.2:3b"
OLLAMA_URL = "http://10.30.1.34:11434/api/chat"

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