import io
import importlib.util
import json
import logging
import os
import shutil
import tempfile
import urllib.request
from contextlib import asynccontextmanager, redirect_stderr
from typing import Literal

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session
from starlette.responses import JSONResponse

from database import get_db
from dev_logs import dev_log_buffer, install_stdout_capture
from engines.ai_budget import InternalAiAccess, _current as current_hold
from engines.coach_plan import router as coach_plan_router
from engines.db_queries import get_recent_sets, get_user_profile_context
from engines.isolation import isolated, require_safe_start
from engines.log_redaction import sanitize_exception_for_log, summarize_text_for_log
from engines.llm_router import resolve_llm_provider
from engines.paid_readiness import router as paid_readiness_router
from engines.quicklog.nlp_engine import parse_natural_language_log
from engines.quicklog.diet_parser import parse_diet_log
from engines.routine_pipeline import generate_smart_routine
from engines.schemas import RoutineDraftResponse, RoutineFeedbackRequest, RoutineFeedbackResponse, RoutineRequest
from engines.supplement.supplement_engine import SupplementRAGEngine
from engines.supplement_history import resolve_follow_up_question
from models.routine_feedback import RoutineFeedback

load_dotenv()
install_stdout_capture()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

whisper_model = None
supplement_rag = None

# Either one selects the exercise catalog file, even when it is empty.
_CATALOG_ENV = ("FITCORE_AI_EXERCISE_CATALOG_PATH", "FITCORE_AI_EXERCISE_CATALOG_SHA256")


def get_supplement_engine() -> SupplementRAGEngine:
    global supplement_rag
    if supplement_rag is None:
        supplement_rag = SupplementRAGEngine(db_path=os.environ.get("SUPPLEMENT_RAG_DB_PATH", "./data/chroma_db"))
    return supplement_rag


def preload_products() -> None:
    """Isolated mode, on request: the first paid call must not wait for the product index, nor run without it."""
    if not isolated() or os.environ.get("FITCORE_AI_PRELOAD_PRODUCTS", "").strip().lower() != "true":
        return
    from engines.food.curated_products import _processed_index

    count = len(_processed_index())
    # Compared as text: an unset or malformed number never matches. An absent index is empty, so "0" is refused too.
    if not count or str(count) != os.environ.get("FITCORE_AI_EXPECTED_PRODUCTS", "").strip():
        raise RuntimeError(f"Product index refuses to start: {count} products do not match FITCORE_AI_EXPECTED_PRODUCTS")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global whisper_model, supplement_rag

    require_safe_start()
    preload_products()
    logger.info("\n" + "=" * 40)
    logger.info("[server startup] loading optional AI engines")

    if whisper_model is None and os.environ.get("WHISPER_PRELOAD", "false").strip().lower() == "true":
        logger.info("[STT] loading Whisper model")
        from faster_whisper import WhisperModel

        whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
        logger.info("[STT] Whisper model loaded")
    elif os.environ.get("WHISPER_PRELOAD", "false").strip().lower() != "true":
        logger.info("[STT] startup preload skipped")

    if supplement_rag is None:
        logger.info("[Supplement RAG] startup load")
        try:
            with redirect_stderr(io.StringIO()):
                supplement_rag = SupplementRAGEngine(db_path=os.environ.get("SUPPLEMENT_RAG_DB_PATH", "./data/chroma_db"))
            if getattr(supplement_rag, "ready", False):
                logger.info("[Supplement RAG] full mode ready")
            else:
                logger.warning(f"[Supplement RAG] degraded mode {getattr(supplement_rag, 'degraded_reason', 'unavailable')}")
        except Exception as exc:
            logger.warning(f"[Supplement RAG] startup fallback {sanitize_exception_for_log(exc)}")
            supplement_rag = SupplementRAGEngine(db_path=os.environ.get("SUPPLEMENT_RAG_DB_PATH", "./data/chroma_db"))

    logger.info("[server startup] ready")
    logger.info("=" * 40 + "\n")

    yield

    whisper_model = None
    supplement_rag = None
    logger.info("\n[server shutdown] optional AI engines cleared")


app = FastAPI(title="Fit-Core AI Server", lifespan=lifespan)

app.add_middleware(InternalAiAccess)
_default_origins = "http://localhost:3000,http://localhost:3001"
_cors_origins = [origin.strip() for origin in os.environ.get("AI_CORS_ALLOWED_ORIGINS", _default_origins).split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(paid_readiness_router)
app.include_router(coach_plan_router)


@app.get("/api/dev/logs")
def api_dev_logs(limit: int = 120):
    if resolve_llm_provider().is_production:
        raise HTTPException(status_code=404, detail="Not found")
    return dev_log_buffer.tail(limit)


@app.get("/api/health")
@app.get("/api/ai/health")
@app.get("/health")
def api_health():
    rag_ready = bool(getattr(supplement_rag, "ready", False)) if supplement_rag is not None else False
    provider_config = resolve_llm_provider()

    local = provider_config.effective_provider == "local"
    # Configuration only. Health checks must never send a paid prompt.
    llm_status = "up" if os.environ.get("OPENAI_API_KEY", "").strip() else "down"
    if local:
        llm_status = "down"
        try:
            ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
            req = urllib.request.Request(f"{ollama_url}/api/version")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200:
                    llm_status = "up"
        except Exception:
            llm_status = "down"

    return {
        "ai": "up",
        "llm": llm_status,
        "appEnv": os.environ.get("APP_ENV", "local"),
        "llmProvider": provider_config.requested_provider,
        "llmProviderConfigured": provider_config.requested_provider,
        "llmProviderEffective": provider_config.effective_provider,
        "allowLocalLlmInProduction": provider_config.local_allowed_in_production,
        "localLlmModel": provider_config.model_name if local else None,
        "ollamaBaseUrlConfigured": local and bool(os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")),
        "supplementRag": "ready" if rag_ready else "degraded_or_not_loaded",
        "whisperPreload": os.environ.get("WHISPER_PRELOAD", "false").strip().lower() == "true",
    }


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    def sanitize_error(error: dict) -> dict:
        sanitized = dict(error)
        loc = sanitized.get("loc") or []
        sensitive_fields = {
            "body",
            "request_body",
            "text",
            "question",
            "history",
            "content",
            "transcript",
            "user_note",
            "userNote",
        }
        if any(part in sensitive_fields for part in loc):
            sanitized["input"] = "[REDACTED]"
        if "ctx" in sanitized:
            sanitized["ctx"] = {key: str(value) for key, value in sanitized["ctx"].items()}
        return sanitized

    sanitized_errors = [sanitize_error(error) for error in exc.errors()]
    logger.warning("[validation error] count=%d", len(sanitized_errors))
    return JSONResponse(status_code=422, content={"detail": sanitized_errors})


def _catalog_mode_context(raw_context: dict | None, user_id: str | None):
    """The profile and recent sets that the backend sent, once the caller and the catalog file are verified."""
    # The middleware admits keyless local development without a token. Only a verified token leaves a hold.
    if current_hold.get() is None:
        raise HTTPException(status_code=403, detail="Forbidden")
    from engines.exercise_catalog import configured_catalog
    from engines.routine_context import parse_routine_context

    if not configured_catalog():
        raise RuntimeError("Exercise catalog unavailable")
    try:
        return parse_routine_context(raw_context, user_id)
    except ValueError:
        # Personal data: the caller learns that it was refused, and the log learns nothing.
        raise HTTPException(status_code=422, detail="Invalid routine context") from None


@app.post("/api/ai/generate-routine", response_model=RoutineDraftResponse, response_model_by_alias=True)
def api_generate_routine(req: RoutineRequest, db: Session = Depends(get_db)):
    try:
        logger.info("[routine generation request]")
        raw_context = getattr(req, "routine_context", None)
        if raw_context is not None:
            req.routine_context = None  # Nothing after this may see it. Without a catalog file it is ignored.
        if isolated() or any(name in os.environ for name in _CATALOG_ENV):
            profile, recent_sets = _catalog_mode_context(raw_context, req.user_id)
            # No session: a missing profile or history must never be looked up in SQL instead.
            return generate_smart_routine(req, None, profile=profile, recent_sets=recent_sets)
        profile = get_user_profile_context(db, req.user_id)
        recent_sets = get_recent_sets(db, req.user_id)
        return generate_smart_routine(req, db, profile=profile, recent_sets=recent_sets)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"[Routine Error] {sanitize_exception_for_log(exc)}")
        raise HTTPException(status_code=500, detail="Routine generation unavailable") from None


@app.post(
    "/api/ai/routine-feedback",
    response_model=RoutineFeedbackResponse,
    status_code=201,
)
def api_routine_feedback(req: RoutineFeedbackRequest, db: Session = Depends(get_db)):
    user_note = req.user_note.strip() if req.user_note else None
    if user_note == "":
        user_note = None
    feedback = RoutineFeedback(
        user_id=req.user_id,
        routine_draft_id=req.routine_draft_id,
        rating=req.rating,
        completed=req.completed,
        accepted_without_edits=req.accepted_without_edits,
        skipped_exercise_ids=req.skipped_exercises,
        edited_exercises=[item.model_dump() for item in req.edited_exercises],
        user_note=user_note,
        source="api",
    )
    try:
        db.add(feedback)
        db.commit()
        db.refresh(feedback)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to store routine feedback") from exc

    return RoutineFeedbackResponse(
        feedback_id=feedback.id,
        stored_at=feedback.created_at.isoformat(),
    )


class LogRequest(BaseModel):
    text: str


@app.post("/api/ai/parse-log")
def api_parse_log(req: LogRequest):
    try:
        logger.info(f"[quicklog parse request] {summarize_text_for_log(req.text)}")
        result_json_str = parse_natural_language_log(req.text)
        return json.loads(result_json_str)
    except Exception as exc:
        logger.error(f"[NLP Error] {sanitize_exception_for_log(exc)}")
        fallback = parse_natural_language_log("")
        return json.loads(fallback)


@app.post("/api/ai/parse-diet")
def api_parse_diet(req: LogRequest):
    try:
        logger.info(f"[diet parse request] {summarize_text_for_log(req.text)}")
        result_json_str = parse_diet_log(req.text)
        return json.loads(result_json_str)
    except Exception as exc:
        logger.error(f"[Diet NLP Error] {sanitize_exception_for_log(exc)}")
        fallback = parse_diet_log("")
        return json.loads(fallback)


@app.post("/api/ai/stt")
async def api_speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = ""
    try:
        logger.info(f"[STT request] {summarize_text_for_log(audio_file.filename or '')}")
        if importlib.util.find_spec("faster_whisper") is None or shutil.which("ffmpeg") is None:
            return {
                "text": "",
                "status": "unavailable",
                "message": "음성 인식 기능은 현재 데모 환경에서 비활성화되어 있습니다. 텍스트 입력을 사용해 주세요.",
            }

        audio_bytes = await audio_file.read()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_file:
            temp_file.write(audio_bytes)
            temp_file_path = temp_file.name

        global whisper_model
        if whisper_model is None:
            logger.info("[STT] lazy loading Whisper model")
            from faster_whisper import WhisperModel

            whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
            logger.info("[STT] Whisper model loaded")
        segments, info = whisper_model.transcribe(temp_file_path, beam_size=5, language="ko")
        transcript = " ".join([segment.text for segment in segments])
        logger.info(f"[STT result] {summarize_text_for_log(transcript)}")
        return {"text": transcript, "status": "success"}
    except Exception as exc:
        logger.warning(f"[STT Error] {sanitize_exception_for_log(exc)}")
        return {
            "text": "",
            "status": "unavailable",
            "message": "음성 인식 기능은 현재 데모 환경에서 사용할 수 없습니다. 텍스트 입력을 사용해 주세요.",
        }
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)


CHAT_TURN_MAX_CONTENT_CHARS = 2000
CHAT_HISTORY_MAX_TURNS = 12


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

    @field_validator("content", mode="before")
    @classmethod
    def _truncate_content(cls, value):
        if isinstance(value, str) and len(value) > CHAT_TURN_MAX_CONTENT_CHARS:
            return value[:CHAT_TURN_MAX_CONTENT_CHARS]
        return value


class SupplementChatRequest(BaseModel):
    question: str
    history: list[ChatTurn] = Field(default_factory=list)
    estimateOnly: Literal[True] | None = None

    @field_validator("history", mode="before")
    @classmethod
    def _keep_recent_turns(cls, value):
        if value is None:
            return []
        if isinstance(value, list) and len(value) > CHAT_HISTORY_MAX_TURNS:
            return value[-CHAT_HISTORY_MAX_TURNS:]
        return value


@app.post("/api/ai/supplement-chat")
def api_supplement_chat(req: SupplementChatRequest):
    question = req.question
    if req.estimateOnly:
        from engines.supplement.personal_estimate import estimate
        return estimate("" if req.history else question)
    try:
        logger.info(f"[supplement question] {summarize_text_for_log(req.question)}")
        if req.history:
            question = resolve_follow_up_question(req.question, req.history)
            logger.info(f"[supplement history] turns={len(req.history)} follow_up_rewritten={question != req.question}")
        return get_supplement_engine().answer_question(question)
    except Exception as exc:
        logger.error(f"[Supplement Error] {sanitize_exception_for_log(exc)}")
        return SupplementRAGEngine.degraded("endpoint_runtime_error").answer_question(question)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
