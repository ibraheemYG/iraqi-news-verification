# config.py
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent / '.env'
if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True) 

# Check DEBUG mode
DEBUG = os.getenv('DEBUG', '').lower() in ('true', '1', 'yes')

# 1. Telegram API Credentials
_tg_id_str = os.getenv('TELEGRAM_API_ID', '').strip()
if DEBUG:
    print(f"DEBUG: TELEGRAM_API_ID loaded: {'*' * len(_tg_id_str) if _tg_id_str else 'NOT SET'}")

try:
    TG_API_ID = int(_tg_id_str) if _tg_id_str else 0
except ValueError:
    TG_API_ID = 0

TG_API_HASH = os.getenv('TELEGRAM_API_HASH', '')
TG_STRING_SESSION = os.getenv('TELEGRAM_STRING_SESSION', None)
TG_PROXY_URL = os.getenv('TELEGRAM_PROXY_URL', '').strip()

# 1.b LLM provider — Groq (Llama 3.3)
GROQ_API_KEY = os.getenv('GROQ_API_KEY', '')

# 2. Trusted Telegram Channels
# Add the usernames of the public channels you want to use as your knowledge base.
# Examples are provided below. You can add or remove channels as needed.
# Make sure the bot/user account has access to these channels.

# Define official ministry channels for higher reliability ranking
OFFICIAL_MINISTRY_CHANNELS = [
    "IraqiPmo",              # Prime Minister Office
    "ministry_of_oil",       # Ministry of Oil
    "Educationiq",           # Ministry of Education
    "MODiraq",               # Ministry of Defense
    "molsa2023",             # Ministry of Labor
    "moiiraqi",              # Ministry of Interior
    "mohesr_official_channel" # Ministry of Higher Education
]

TRUSTED_CHANNELS = [
    # Updated per user request (Nov 1, 2025)
    "iraqfpg",
    # News & TV
    "alsumariatviraq",
    "alrabiaatv",
    "alsharqiyagroup",
    "fallujahtv",
    "UtvIraq",
    "Tech4peace",
    "inainaiq",
    "baghdadtoday",
    "IraqiPmo",
    "iraqi1_news",
    # Government & Ministries
    "ministry_of_oil",
    "Educationiq",
    "MODiraq",
    "molsa2023",
    "moiiraqi",
    "mohesr_official_channel",
    "BROTHERSIRQ",
    # "iraqedu" was removed on 2026-09-06: it is not an official channel, so it
    # does not belong in the trusted list the indexer polls. Articles already
    # collected from it stay in the knowledge base -- removing them would change
    # the corpus the reported results were measured against.
]

# Removed - moved to environment variable above
# TG_STRING_SESSION = None
