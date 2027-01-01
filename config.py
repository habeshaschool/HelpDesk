"""Configuration — .env + env vars, flat and small."""
import os

from dotenv import load_dotenv
load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
MODEL = os.getenv("MODEL", "llama3.1:8b")
DB_PATH = os.getenv("DB_PATH", "app.db")
PORT = int(os.getenv("PORT", "8300"))
TG_TOKEN = os.getenv("TG_TOKEN", "")
SUPER_ADMIN = os.getenv("SUPER_ADMIN", "habeshaschool@gmail.com")
SUPER_ADMIN_PASSWORD = os.getenv("SUPER_ADMIN_PASSWORD", "admin123")

# deployment scope — one instance serves one country
COUNTRY = os.getenv("COUNTRY", "ET")
_CURRENCY = {"ET": "ETB", "US": "USD", "KE": "KES", "NG": "NGN",
             "GB": "GBP", "AE": "AED"}
CURRENCY = os.getenv("CURRENCY", _CURRENCY.get(COUNTRY, "ETB"))

# cookies get Secure only when the app sits behind HTTPS
# (Cloudflare/proxy termination) — local http dev stays open
SECURE_COOKIES = os.getenv("SECURE_COOKIES", "") == "1"
