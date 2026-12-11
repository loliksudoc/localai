from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import settings

CONTROL_TOKEN = re.compile(r"<\|[a-z_]{2,20}\|>")
INVISIBLE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f​-‏  ﻿]")


def clean(value: str) -> str:
    value = INVISIBLE.sub("", value)
    value = CONTROL_TOKEN.sub(" ", value)
    return value.strip()


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=settings.max_message_chars)

    @field_validator("content")
    @classmethod
    def strip_control(cls, value: str) -> str:
        cleaned = clean(value)
        if not cleaned:
            raise ValueError("empty content")
        return cleaned


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[Message] = Field(min_length=1, max_length=settings.max_history_messages)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    max_new_tokens: int = Field(default=256, ge=16, le=settings.max_new_tokens)

    @field_validator("messages")
    @classmethod
    def last_is_user(cls, value: list[Message]) -> list[Message]:
        if value[-1].role != "user":
            raise ValueError("last message must come from the user")
        return value


class UnlockRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=128)


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nickname: str = Field(min_length=3, max_length=24)
    password: str = Field(min_length=settings.min_password_chars, max_length=128)
    invite: str = Field(default="", max_length=128)

    @field_validator("nickname")
    @classmethod
    def clean_nickname(cls, value: str) -> str:
        cleaned = clean(value)
        if not cleaned:
            raise ValueError("empty nickname")
        return cleaned


class FactsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    facts: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("facts")
    @classmethod
    def clean_facts(cls, value: list[str]) -> list[str]:
        return [clean(item)[:120] for item in value if clean(item)]
