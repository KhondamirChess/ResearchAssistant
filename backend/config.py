"""Settings loaded from .env (see .env.example)."""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# какая LLM работает в агенте:
#   "anthropic" - Claude (платно)
#   "gemini"    - Gemini (есть бесплатный уровень)
#   "openai"    - любой OpenAI-совместимый сервер: наш сервер, vLLM, Ollama, LM Studio...
#                 для него нужны LLM_BASE_URL и LLM_MODEL, ключ LLM_API_KEY - если сервер его требует
PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

CLAUDE_MODEL = os.getenv("LLM_MODEL", "claude-haiku-4-5-20251001").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
# Gemini принимает запросы в формате OpenAI по этому адресу
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

if PROVIDER == "openai":
    MODEL = os.getenv("LLM_MODEL", "").strip()
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()
    LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
    LLM_KEY_NAME = "LLM_API_KEY"
elif PROVIDER == "gemini":
    MODEL, LLM_BASE_URL = GEMINI_MODEL, GEMINI_BASE_URL
    LLM_API_KEY, LLM_KEY_NAME = GEMINI_API_KEY, "GEMINI_API_KEY"
else:
    MODEL, LLM_BASE_URL = CLAUDE_MODEL, ""
    LLM_API_KEY, LLM_KEY_NAME = ANTHROPIC_API_KEY, "ANTHROPIC_API_KEY"


def llm_problem() -> str | None:
    """Что не так с настройками LLM (текст для пользователя) или None, если всё готово."""
    if PROVIDER not in ("anthropic", "gemini", "openai"):
        return f"Unknown LLM_PROVIDER={PROVIDER!r} in .env (use anthropic, gemini or openai)."
    if PROVIDER == "openai":
        # свой сервер часто работает без ключа, поэтому ключ не обязателен
        missing = [n for n, v in (("LLM_BASE_URL", LLM_BASE_URL), ("LLM_MODEL", MODEL)) if not v]
        if missing:
            return f"{', '.join(missing)} missing in .env. Add it and restart the server."
        return None
    if not LLM_API_KEY:
        return f"{LLM_KEY_NAME} is missing in .env. Add the key and restart the server."
    return None


PRICE_IN = float(os.getenv("PRICE_PER_MTOK_INPUT", "0") or 0)
PRICE_OUT = float(os.getenv("PRICE_PER_MTOK_OUTPUT", "0") or 0)

DATA_DIR = ROOT / "data"
FRONTEND_DIR = ROOT / "frontend"
HISTORY_FILE = DATA_DIR / "history.json"
LOG_DIR = ROOT / "logs"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()


def setup_logging() -> None:
    """Настраивает логгер "backend": вывод в консоль и в logs/app.log."""
    logger = logging.getLogger("backend")
    if logger.handlers:  # уже настроен (например, повторный импорт при --reload)
        return
    LOG_DIR.mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    # файл ротируется: максимум 1 МБ, храним 3 старые копии
    file_h = RotatingFileHandler(LOG_DIR / "app.log", maxBytes=1_000_000,
                                 backupCount=3, encoding="utf-8")
    console_h = logging.StreamHandler()
    for h in (file_h, console_h):
        h.setFormatter(fmt)
        logger.addHandler(h)
    logger.setLevel(LOG_LEVEL)
    logger.propagate = False  # не дублируем сообщения через root-логгер uvicorn
