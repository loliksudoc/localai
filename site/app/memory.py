from __future__ import annotations

import re
import time

from .store import Profile, get_store

MAX_FACTS = 20
MAX_FACT_CHARS = 120
MAX_HISTORY = 40

STOP = r"(?=\s+(?:и|а|но|или|потому|поэтому|хотя|чтобы|когда|если)\b|[,.!?;]|$)"

PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bменя\s+зовут\s+([A-Za-zА-Яа-яЁё\-]{2,24})", re.I), "Имя: {0}"),
    (re.compile(r"\bмне\s+(\d{1,2})\s*(?:год|года|лет)", re.I), "Возраст: {0}"),
    (re.compile(r"\bя\s+(?:живу|живём|живем)\s+в\s+([A-Za-zА-Яа-яЁё\-]+(?:\s+[A-Za-zА-Яа-яЁё\-]+){0,2}?)" + STOP, re.I),
     "Город: {0}"),
    (re.compile(r"\b(?:я|и)\s+(?:работаю|учусь)\s+([^,.!?;]{3,40}?)" + STOP, re.I), "Занятие: {0}"),
    (re.compile(r"\bя\s+не\s+люблю\s+([^,.!?;]{3,40}?)" + STOP, re.I), "Не нравится: {0}"),
    (re.compile(r"(?<!не\s)\bя\s+люблю\s+([^,.!?;]{3,40}?)" + STOP, re.I), "Нравится: {0}"),
    (re.compile(r"\bу\s+меня\s+есть\s+([^,.!?;]{3,40}?)" + STOP, re.I), "Есть: {0}"),
]


def tidy(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip(" .,:;-")
    return value[:MAX_FACT_CHARS]


def extract_facts(text: str) -> list[str]:
    found = []
    for pattern, template in PATTERNS:
        match = pattern.search(text)
        if match:
            value = tidy(match.group(1))
            if len(value) >= 2:
                found.append(template.format(value))
    return found


def merge_facts(existing: list[str], incoming: list[str]) -> list[str]:
    merged = list(existing)
    for fact in incoming:
        label = fact.split(":", 1)[0]
        merged = [item for item in merged if not item.startswith(label + ":")]
        merged.append(fact)
    return merged[-MAX_FACTS:]


def load(uid: str) -> Profile:
    return get_store().load_profile(uid)


def remember(uid: str, user_text: str, answer: str) -> Profile:
    store = get_store()
    profile = store.load_profile(uid)
    facts = extract_facts(user_text)
    if facts:
        profile.facts = merge_facts(profile.facts, facts)
    profile.messages.append({"role": "user", "content": user_text[:1000], "at": time.time()})
    if answer:
        profile.messages.append({"role": "assistant", "content": answer[:1000], "at": time.time()})
    profile.messages = profile.messages[-MAX_HISTORY:]
    store.save_profile(profile)
    return profile


def replace_facts(uid: str, facts: list[str]) -> Profile:
    store = get_store()
    profile = store.load_profile(uid)
    profile.facts = [tidy(fact) for fact in facts if tidy(fact)][:MAX_FACTS]
    store.save_profile(profile)
    return profile


def forget(uid: str, keep_facts: bool = False) -> Profile:
    store = get_store()
    profile = store.load_profile(uid)
    profile.messages = []
    if not keep_facts:
        profile.facts = []
    store.save_profile(profile)
    return profile


def system_prompt(base: str, profile: Profile | None) -> str:
    if profile is None or not profile.facts:
        return base
    known = "; ".join(profile.facts[-8:])
    return f"{base} Что известно о собеседнике: {known}."
