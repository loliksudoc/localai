from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import Lock
from urllib.parse import urlparse

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware

from .config import settings

SESSION_COOKIE = "sid"


def sign(payload: dict) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    body = base64.urlsafe_b64encode(raw).rstrip(b"=")
    mac = hmac.new(settings.secret_key.encode(), body, hashlib.sha256).digest()
    return f"{body.decode()}.{base64.urlsafe_b64encode(mac).rstrip(b'=').decode()}"


def unsign(token: str) -> dict | None:
    try:
        body, mac = token.split(".", 1)
    except ValueError:
        return None
    expected = hmac.new(settings.secret_key.encode(), body.encode(), hashlib.sha256).digest()
    given = base64.urlsafe_b64decode(mac + "=" * (-len(mac) % 4))
    if not hmac.compare_digest(expected, given):
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except (ValueError, json.JSONDecodeError):
        return None
    if payload.get("exp", 0) < time.time():
        return None
    return payload


def issue_session(response: Response, uid: str = "", nickname: str = "", gate_only: bool = False) -> None:
    payload = {
        "iat": int(time.time()),
        "exp": int(time.time()) + settings.session_ttl_days * 86400,
        "gate": gate_only,
    }
    if uid:
        payload["uid"] = uid
        payload["nick"] = nickname
    response.set_cookie(
        SESSION_COOKIE,
        sign(payload),
        max_age=settings.session_ttl_days * 86400,
        httponly=True,
        samesite="lax",
        secure=not settings.debug,
        path="/",
    )


def clear_session(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/")


def session_payload(request: Request) -> dict | None:
    token = request.cookies.get(SESSION_COOKIE)
    return unsign(token) if token else None


def has_session(request: Request) -> bool:
    return session_payload(request) is not None


def current_user(request: Request) -> dict | None:
    payload = session_payload(request)
    if payload and payload.get("uid"):
        return {"uid": payload["uid"], "nick": payload.get("nick", "")}
    return None


def check_access_code(candidate: str) -> bool:
    if not settings.access_code:
        return True
    return hmac.compare_digest(candidate.strip().encode(), settings.access_code.encode())


def check_invite(candidate: str) -> bool:
    if not settings.invite_code:
        return False
    return hmac.compare_digest(candidate.strip().encode(), settings.invite_code.encode())


def signup_mode() -> str:
    if settings.registration_open:
        return "open"
    if settings.invite_code:
        return "invite"
    return "closed"


def client_ip(request: Request) -> str:
    direct = request.client.host if request.client else "0.0.0.0"
    if direct not in settings.trusted_proxies:
        return direct
    forwarded = request.headers.get("x-forwarded-for", "")
    for candidate in reversed([part.strip() for part in forwarded.split(",") if part.strip()]):
        try:
            ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if candidate not in settings.trusted_proxies:
            return candidate
    return direct


def anonymise(ip: str) -> str:
    return hashlib.blake2s(f"{ip}{settings.secret_key}".encode(), digest_size=6).hexdigest()


def origin_allowed(request: Request) -> bool:
    origin = request.headers.get("origin")
    if origin is None:
        return True
    if settings.debug and urlparse(origin).hostname in {"127.0.0.1", "localhost"}:
        return True
    return origin in settings.allowed_origins


@dataclass
class Bucket:
    tokens: float
    updated: float


class RateLimiter:
    def __init__(self, burst: int, refill_seconds: float, daily_limit: int):
        self.burst = burst
        self.refill = refill_seconds
        self.daily_limit = daily_limit
        self._buckets: dict[str, Bucket] = {}
        self._day: dict[str, deque[float]] = defaultdict(deque)
        self._active: dict[str, int] = defaultdict(int)
        self._lock = Lock()

    def take(self, key: str) -> tuple[bool, str]:
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = Bucket(float(self.burst), now)
                self._buckets[key] = bucket
            bucket.tokens = min(self.burst, bucket.tokens + (now - bucket.updated) / self.refill)
            bucket.updated = now
            if bucket.tokens < 1:
                return False, "too_fast"

            wall = time.time()
            history = self._day[key]
            while history and wall - history[0] > 86400:
                history.popleft()
            if len(history) >= self.daily_limit:
                return False, "daily_limit"

            if self._active[key] >= 1:
                return False, "already_generating"

            bucket.tokens -= 1
            history.append(wall)
            self._active[key] += 1
            return True, ""

    def release(self, key: str) -> None:
        with self._lock:
            self._active[key] = max(0, self._active[key] - 1)

    def sweep(self) -> None:
        cutoff = time.monotonic() - 3600
        with self._lock:
            for key in [k for k, b in self._buckets.items() if b.updated < cutoff]:
                self._buckets.pop(key, None)
                self._day.pop(key, None)
                self._active.pop(key, None)


limiter = RateLimiter(settings.rate_burst, settings.rate_refill_seconds, settings.daily_request_limit)

CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "object-src 'none'"
)


class SecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.method not in {"GET", "HEAD", "POST"}:
            return JSONResponse({"error": "method_not_allowed"}, status_code=405)

        length = request.headers.get("content-length")
        ceiling = (settings.max_audio_bytes if request.url.path == "/api/transcribe"
                   else settings.max_body_bytes)
        if length and length.isdigit() and int(length) > ceiling:
            return JSONResponse({"error": "payload_too_large"}, status_code=413)

        if request.method == "POST" and not origin_allowed(request):
            return JSONResponse({"error": "bad_origin"}, status_code=403)

        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        microphone = "(self)" if settings.voice_enabled else "()"
        response.headers["Permissions-Policy"] = (
            f"geolocation=(), microphone={microphone}, camera=(), payment=()")
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if not settings.debug:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if "server" in response.headers:
            del response.headers["server"]
        return response
