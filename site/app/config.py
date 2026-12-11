from __future__ import annotations

import os
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _list(name: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Ailan")
    host: str = os.getenv("APP_HOST", "127.0.0.1")
    port: int = _int("APP_PORT", 8080)
    debug: bool = _bool("DEBUG", False)

    secret_key: str = os.getenv("SECRET_KEY", "")
    access_code: str = os.getenv("ACCESS_CODE", "")
    allowed_origins: list[str] = field(default_factory=lambda: _list("ALLOWED_ORIGINS"))
    trusted_proxies: list[str] = field(default_factory=lambda: _list("TRUSTED_PROXIES"))

    checkpoint: Path = ROOT / os.getenv("MODEL_CHECKPOINT", "../my_custom_llm/checkpoints/sft/best.pt")
    tokenizer: Path = ROOT / os.getenv("MODEL_TOKENIZER", "../my_custom_llm/tokenizer/tokenizer.json")
    device: str = os.getenv("MODEL_DEVICE", "cpu")

    firebase_credentials: str = os.getenv("FIREBASE_CREDENTIALS", "")
    firebase_project: str = os.getenv("FIREBASE_PROJECT", "")
    registration_open: bool = _bool("REGISTRATION_OPEN", True)
    invite_code: str = os.getenv("INVITE_CODE", "")
    min_password_chars: int = _int("MIN_PASSWORD_CHARS", 8)

    max_message_chars: int = _int("MAX_MESSAGE_CHARS", 2000)
    max_history_messages: int = _int("MAX_HISTORY_MESSAGES", 12)
    max_new_tokens: int = _int("MAX_NEW_TOKENS", 400)
    generation_timeout: int = _int("GENERATION_TIMEOUT", 120)
    queue_size: int = _int("QUEUE_SIZE", 8)

    rate_burst: int = _int("RATE_BURST", 10)
    rate_refill_seconds: int = _int("RATE_REFILL_SECONDS", 12)
    daily_request_limit: int = _int("DAILY_REQUEST_LIMIT", 300)

    max_body_bytes: int = 64 * 1024
    session_ttl_days: int = 7

    retrieval_enabled: bool = _bool("RETRIEVAL_ENABLED", True)
    retrieval_path: Path = ROOT / os.getenv(
        "RETRIEVAL_PATH", "../my_custom_llm/data/raw/dialogues_life.jsonl")
    retrieval_min_score: float = float(os.getenv("RETRIEVAL_MIN_SCORE", "13.0"))
    retrieval_min_overlap: float = float(os.getenv("RETRIEVAL_MIN_OVERLAP", "0.6"))

    voice_enabled: bool = _bool("VOICE_ENABLED", True)
    whisper_model: str = os.getenv("WHISPER_MODEL", "small")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "cpu")
    whisper_compute: str = os.getenv("WHISPER_COMPUTE", "int8")
    whisper_beam: int = _int("WHISPER_BEAM", 1)
    whisper_cache: Path = ROOT / os.getenv("WHISPER_CACHE", "var/whisper")
    max_audio_bytes: int = _int("MAX_AUDIO_BYTES", 2 * 1024 * 1024)
    max_audio_seconds: int = _int("MAX_AUDIO_SECONDS", 60)

    def validate(self) -> None:
        problems = []
        if not self.secret_key or len(self.secret_key) < 32:
            problems.append("SECRET_KEY must be set to at least 32 random characters")
        if not self.debug and not self.allowed_origins:
            problems.append("ALLOWED_ORIGINS must list the public site address")
        if not self.checkpoint.exists():
            problems.append(f"checkpoint not found: {self.checkpoint}")
        if not self.tokenizer.exists():
            problems.append(f"tokenizer not found: {self.tokenizer}")
        if problems:
            for item in problems:
                print(f"configuration error: {item}", file=sys.stderr)
            print(f"\ngenerate a key with:  python -c \"import secrets; print(secrets.token_urlsafe(48))\"",
                  file=sys.stderr)
            raise SystemExit(1)


settings = Settings()
