from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import auth, memory, retrieval, speech
from .config import settings
from .engine import Job, get_engine, start_engine
from .schemas import ChatRequest, Credentials, FactsRequest, UnlockRequest
from .security import (
    SecurityMiddleware,
    anonymise,
    check_access_code,
    check_invite,
    clear_session,
    client_ip,
    current_user,
    has_session,
    issue_session,
    limiter,
    signup_mode,
)
from .store import store_backend

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(settings.app_name)

STATIC = Path(__file__).resolve().parent / "static"
BASE_PROMPT = "Ты — дружелюбный помощник. Отвечай по-русски, коротко и по делу."


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate()
    start_engine()
    log.info("storage backend: %s", store_backend())
    sweeper = asyncio.create_task(_sweep())
    try:
        yield
    finally:
        sweeper.cancel()


async def _sweep() -> None:
    while True:
        await asyncio.sleep(600)
        limiter.sweep()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(SecurityMiddleware)
app.mount("/assets", StaticFiles(directory=STATIC, html=False), name="assets")


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse({"error": "invalid_request"}, status_code=422)


@app.exception_handler(Exception)
async def on_error(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse({"error": "internal_error"}, status_code=500)


@app.api_route("/", methods=["GET", "HEAD"])
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/signup")
async def signup_page() -> FileResponse:
    return FileResponse(STATIC / "signup.html")


@app.get("/api/info")
async def info(request: Request) -> JSONResponse:
    data = get_engine().info
    session = current_user(request)
    data["locked"] = bool(settings.access_code) and not has_session(request)
    data["signup"] = signup_mode()
    data["voice"] = settings.voice_enabled and speech.available()
    data["voice_seconds"] = settings.max_audio_seconds
    data["user"] = {"nickname": session["nick"]} if session else None
    if session:
        profile = memory.load(session["uid"])
        data["facts"] = profile.facts
        data["history"] = [
            {"role": item["role"], "content": item["content"]} for item in profile.messages[-20:]
        ]
    return JSONResponse(data)


@app.post("/api/unlock")
async def unlock(request: Request, payload: UnlockRequest) -> JSONResponse:
    ip = client_ip(request)
    allowed, reason = limiter.take(f"unlock:{anonymise(ip)}")
    limiter.release(f"unlock:{anonymise(ip)}")
    if not allowed:
        return JSONResponse({"error": reason}, status_code=429)

    await asyncio.sleep(0.4)
    if not check_access_code(payload.code):
        log.warning("failed unlock from %s", anonymise(ip))
        return JSONResponse({"error": "invalid_code"}, status_code=401)

    response = JSONResponse({"ok": True})
    issue_session(response, gate_only=True)
    return response


@app.post("/api/register")
async def register(request: Request, payload: Credentials) -> JSONResponse:
    mode = signup_mode()
    if mode == "closed":
        return JSONResponse({"error": "registration_closed"}, status_code=403)

    key = f"auth:{anonymise(client_ip(request))}"
    allowed, reason = limiter.take(key)
    limiter.release(key)
    if not allowed:
        return JSONResponse({"error": reason}, status_code=429)

    if mode == "invite":
        await asyncio.sleep(0.4)
        if not check_invite(payload.invite):
            log.warning("bad invite from %s", anonymise(client_ip(request)))
            return JSONResponse({"error": "bad_invite"}, status_code=403)

    if not auth.valid_nickname(payload.nickname):
        return JSONResponse({"error": "bad_nickname"}, status_code=422)

    user = await asyncio.to_thread(auth.register, payload.nickname, payload.password)
    if user is None:
        return JSONResponse({"error": "nickname_taken"}, status_code=409)

    log.info("registered %s", user.uid)
    response = JSONResponse({"ok": True, "nickname": user.nickname})
    issue_session(response, uid=user.uid, nickname=user.nickname)
    return response


@app.post("/api/login")
async def login(request: Request, payload: Credentials) -> JSONResponse:
    key = f"auth:{anonymise(client_ip(request))}"
    allowed, reason = limiter.take(key)
    limiter.release(key)
    if not allowed:
        return JSONResponse({"error": reason}, status_code=429)

    await asyncio.sleep(0.3)
    user = await asyncio.to_thread(auth.authenticate, payload.nickname, payload.password)
    if user is None:
        log.warning("failed login from %s", anonymise(client_ip(request)))
        return JSONResponse({"error": "bad_credentials"}, status_code=401)

    response = JSONResponse({"ok": True, "nickname": user.nickname})
    issue_session(response, uid=user.uid, nickname=user.nickname)
    return response


@app.post("/api/logout")
async def logout() -> JSONResponse:
    response = JSONResponse({"ok": True})
    clear_session(response)
    return response


@app.post("/api/memory")
async def update_memory(request: Request, payload: FactsRequest) -> JSONResponse:
    session = current_user(request)
    if not session:
        return JSONResponse({"error": "unauthorised"}, status_code=401)
    profile = await asyncio.to_thread(memory.replace_facts, session["uid"], payload.facts)
    return JSONResponse({"facts": profile.facts})


@app.post("/api/forget")
async def forget(request: Request) -> JSONResponse:
    session = current_user(request)
    if not session:
        return JSONResponse({"error": "unauthorised"}, status_code=401)
    profile = await asyncio.to_thread(memory.forget, session["uid"])
    return JSONResponse({"facts": profile.facts})


AUDIO_TYPES = ("audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg", "audio/wav", "audio/x-wav")


@app.post("/api/transcribe")
async def transcribe(request: Request) -> JSONResponse:
    if not settings.voice_enabled:
        return JSONResponse({"error": "voice_disabled"}, status_code=404)
    if settings.access_code and not has_session(request):
        return JSONResponse({"error": "locked"}, status_code=401)

    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type not in AUDIO_TYPES:
        return JSONResponse({"error": "bad_audio"}, status_code=415)

    session = current_user(request)
    key = f"voice:{session['uid']}" if session else f"voice:{anonymise(client_ip(request))}"
    allowed, reason = limiter.take(key)
    limiter.release(key)
    if not allowed:
        return JSONResponse({"error": reason}, status_code=429)

    audio = await request.body()
    if not audio:
        return JSONResponse({"error": "empty_audio"}, status_code=400)
    if len(audio) > settings.max_audio_bytes:
        return JSONResponse({"error": "payload_too_large"}, status_code=413)

    try:
        text, seconds = await asyncio.to_thread(speech.transcribe, audio)
    except speech.SpeechUnavailable:
        return JSONResponse({"error": "voice_unavailable"}, status_code=503)
    except Exception:
        log.exception("transcription failed")
        return JSONResponse({"error": "transcription_failed"}, status_code=500)

    if seconds > settings.max_audio_seconds + 5:
        return JSONResponse({"error": "audio_too_long"}, status_code=413)
    return JSONResponse({"text": text[:settings.max_message_chars],
                         "seconds": round(seconds, 1)})


@app.post("/api/chat", response_model=None)
async def chat(request: Request, payload: ChatRequest) -> StreamingResponse | JSONResponse:
    if settings.access_code and not has_session(request):
        return JSONResponse({"error": "locked"}, status_code=401)

    session = current_user(request)
    key = f"chat:{session['uid']}" if session else f"chat:{anonymise(client_ip(request))}"
    allowed, reason = limiter.take(key)
    if not allowed:
        return JSONResponse({"error": reason}, status_code=429)

    profile = memory.load(session["uid"]) if session else None
    engine = get_engine()
    messages = [m.model_dump() for m in payload.messages]
    question = messages[-1]["content"]

    hit = await asyncio.to_thread(retrieval.find, question)
    if hit is not None:
        limiter.release(key)
        return StreamingResponse(
            _stream_found(hit, request, session, question),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    job = Job(
        prompt_ids=engine.build_prompt(messages, memory.system_prompt(BASE_PROMPT, profile)),
        params=_sampling(payload),
        loop=asyncio.get_running_loop(),
        out=asyncio.Queue(),
    )
    if not engine.submit(job):
        limiter.release(key)
        return JSONResponse({"error": "busy"}, status_code=503)

    return StreamingResponse(
        _stream(job, key, request, session, question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


async def _stream_found(hit, request: Request, session: dict | None, question: str):
    try:
        for start in range(0, len(hit.answer), 48):
            if await request.is_disconnected():
                return
            yield _sse({"type": "token", "text": hit.answer[start:start + 48]})
            await asyncio.sleep(0.012)
        yield _sse({"type": "done", "found": {"title": hit.question, "url": hit.url}})
    finally:
        if session:
            try:
                await asyncio.to_thread(memory.remember, session["uid"], question, hit.answer)
            except Exception:
                log.exception("failed to store memory for %s", session["uid"])


def _sampling(payload: ChatRequest):
    from generate import SamplingParams

    return SamplingParams(
        temperature=payload.temperature,
        top_k=50,
        top_p=payload.top_p,
        repetition_penalty=1.1,
        max_new_tokens=payload.max_new_tokens,
    )


async def _stream(job: Job, key: str, request: Request, session: dict | None, question: str):
    answer = []
    try:
        while True:
            try:
                event = await asyncio.wait_for(job.out.get(), timeout=settings.generation_timeout)
            except asyncio.TimeoutError:
                job.cancelled.set()
                yield _sse({"type": "error", "reason": "timeout"})
                return
            if await request.is_disconnected():
                job.cancelled.set()
                return
            if event["type"] == "token":
                answer.append(event["text"])
            yield _sse(event)
            if event["type"] == "done":
                return
    finally:
        job.cancelled.set()
        limiter.release(key)
        if session:
            try:
                await asyncio.to_thread(memory.remember, session["uid"], question, "".join(answer).strip())
            except Exception:
                log.exception("failed to store memory for %s", session["uid"])


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
