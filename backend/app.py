"""FastAPI backend. Run from the project root:  uvicorn backend.app:app --reload"""
import json
import logging
import threading
import time
import uuid
from typing import Iterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .agent import run_agent
from .translate import detect_lang, translate

# логирование настраиваем до создания приложения
config.setup_logging()
log = logging.getLogger("backend.api")

app = FastAPI(title="LLM-Based Agentic Research Assistant", version="0.1")

# ------------------------------------------------------------- history storage
_lock = threading.Lock()
MAX_HISTORY = 50


def _load() -> list[dict]:
    try:
        return json.loads(config.HISTORY_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return []


def _save(items: list[dict]) -> None:
    config.DATA_DIR.mkdir(exist_ok=True)
    config.HISTORY_FILE.write_text(json.dumps(items[:MAX_HISTORY], ensure_ascii=False),
                                   encoding="utf-8")


# ------------------------------------------------------------------- endpoints
class ResearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    max_steps: int = Field(6, ge=1, le=10)
    lang: Literal["en", "ko"] = "en"


@app.get("/api/health")
def health():
    return {"provider": config.PROVIDER,
            "llm_key": config.llm_problem() is None,
            "tavily_key": bool(config.TAVILY_API_KEY),
            "model": config.MODEL}


@app.post("/api/research")
def research(req: ResearchRequest):
    # без ключей агент работать не может
    if problem := config.llm_problem():
        log.warning("request rejected: %s", problem)
        raise HTTPException(400, problem)
    if not config.TAVILY_API_KEY:
        log.warning("request rejected: no TAVILY_API_KEY")
        raise HTTPException(400, "TAVILY_API_KEY is missing in .env (free key at "
                                 "app.tavily.com). Restart the server after adding it.")

    # вопрос обрезаем, чтобы не раздувать лог
    log.info("research start max_steps=%d lang=%s q=%r",
             req.max_steps, req.lang, req.question.strip()[:80])

    def stream() -> Iterator[str]:
        steps, report, metrics, state, failed = [], None, None, None, False
        for ev in run_agent(req.question.strip(), req.max_steps, req.lang):
            if ev["type"] == "step":
                steps.append(ev)
            elif ev["type"] == "state":
                state = ev["state"]  # keep only the latest session state
            elif ev["type"] == "report":
                report = ev["report"]
                # the language the findings were really written in: the model sometimes
                # ignores the requested language, then the browser translates them
                found = detect_lang([f.get("text", "") for f in report.get("findings", [])])
                if found and found != req.lang:
                    log.warning("findings written in %s, requested %s", found, req.lang)
                report["lang"] = found or req.lang
            elif ev["type"] == "metrics":
                metrics = ev
            elif ev["type"] == "error":
                failed = True
                log.error("research failed: %s", ev.get("message"))
            yield json.dumps(ev, ensure_ascii=False) + "\n"
        # итог запроса: успех, число шагов, токены, время
        log.info("research done ok=%s steps=%d metrics=%s",
                 bool(report and not failed), len(steps), metrics)
        if report and not failed:
            item = {"id": uuid.uuid4().hex[:10], "question": req.question.strip(),
                    "lang": req.lang, "created_at": int(time.time()), "steps": steps,
                    "report": report, "metrics": metrics, "state": state}
            with _lock:
                _save([item] + _load())
            # the browser needs the id to store translations of this report later
            yield json.dumps({"type": "saved", "id": item["id"]}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class TranslateRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=30)
    lang: Literal["en", "ko"]
    history_id: str | None = None  # if set, the translation is saved with that run


@app.post("/api/translate")
def translate_report(req: TranslateRequest):
    """Translate report findings into the current UI language."""
    if problem := config.llm_problem():
        raise HTTPException(400, problem)
    try:
        texts = translate(req.texts, req.lang)
    except ValueError as e:
        raise HTTPException(502, str(e))
    except Exception as e:  # API/network problem: show a short message
        log.exception("translation failed")
        raise HTTPException(502, f"translation failed: {type(e).__name__}")
    if req.history_id:
        with _lock:
            items = _load()
            for i in items:
                if i["id"] == req.history_id:
                    i["report"].setdefault("translations", {})[req.lang] = texts
                    _save(items)
                    break
    return {"texts": texts}


@app.get("/api/history")
def history():
    return [{k: i[k] for k in ("id", "question", "created_at")} for i in _load()]


@app.get("/api/history/{item_id}")
def history_item(item_id: str):
    for i in _load():
        if i["id"] == item_id:
            return i
    raise HTTPException(404, "not found")


@app.delete("/api/history")
def clear_history():
    with _lock:
        _save([])
    log.info("history cleared")
    return {"ok": True}


# the web page itself (must be mounted last)
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
