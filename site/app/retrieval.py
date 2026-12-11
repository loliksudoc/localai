"""BM25 search over the collected articles and recipes."""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import settings

log = logging.getLogger("retrieval")

WORD_RE = re.compile(r"[а-яёa-z0-9]+")

STOP = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все",
    "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по",
    "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет", "о", "из", "ему",
    "теперь", "когда", "даже", "ну", "вдруг", "ли", "если", "уже", "или", "ни", "быть",
    "был", "него", "до", "вас", "нибудь", "опять", "уж", "вам", "ведь", "там", "потом",
    "себя", "ничего", "ей", "может", "они", "тут", "где", "есть", "надо", "ней", "для",
    "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз",
    "тоже", "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
    "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти", "мой", "тем",
    "чтобы", "нее", "были", "куда", "зачем", "всех", "никогда", "можно", "при",
    "наконец", "два", "об", "другой", "хоть", "после", "над", "больше", "тот", "через",
    "эти", "нас", "про", "всего", "них", "какая", "много", "разве", "сказал", "три",
    "эту", "моя", "впрочем", "свою", "этой", "перед", "иногда", "лучше", "чуть", "том",
    "нельзя", "такой", "им", "более", "всегда", "конечно", "всю", "между", "это",
}

STOP |= {
    "подробнее", "подробней", "подробно", "дальше", "продолжай", "продолжи",
    "потом", "еще", "короче", "кратко", "снова", "повтори", "расскажи", "скажи",
    "объясни", "напиши", "давай", "пожалуйста",
}

SUFFIXES = (
    "ившись", "ывшись", "ованию", "иваете", "ываете",
    "ующий", "ающий", "ившие", "ывать", "овать", "ениях", "иями", "ями",
    "ами", "ого", "его", "ему", "ому", "ыми", "ими", "ешь", "ете", "ает", "ают",
    "ить", "ать", "еть", "ыть", "ось", "ась", "ись", "ись", "ей", "ой", "ый", "ий",
    "ая", "яя", "ое", "ее", "ые", "ие", "ах", "ях", "ов", "ев", "ам", "ям", "ом",
    "ем", "ую", "юю", "ть", "ся", "ешь",
    "а", "я", "ы", "и", "о", "е", "у", "ю", "ь", "й",
)

MIN_STEM = 4
QUESTION_WEIGHT = 3
BODY_TERMS = 400

INTENT = {
    "как": "method", "чем": "method", "каким": "method",
    "сколько": "quantity",
    "почему": "reason", "зачем": "reason", "отчего": "reason",
    "кто": "identity", "чей": "identity",
    "где": "place", "куда": "place", "откуда": "place",
    "когда": "time",
    "что": "thing", "какой": "thing", "какая": "thing", "какие": "thing",
    "какое": "thing", "чего": "thing",
}


def intents(text: str) -> set[str]:
    return {INTENT[word] for word in WORD_RE.findall(text.lower().replace("ё", "е"))
            if word in INTENT}


def stem(word: str) -> str:
    for suffix in SUFFIXES:
        if len(word) - len(suffix) >= MIN_STEM and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def variants(word: str) -> set[str]:
    forms = {stem(word)}
    if word.startswith("по") and len(word) >= 8:
        forms.add(stem(word[2:]))
    return forms


def groups(text: str) -> list[set[str]]:
    out = []
    for word in WORD_RE.findall(text.lower().replace("ё", "е")):
        if len(word) < 3 or word in STOP:
            continue
        out.append(variants(word))
    return out


def tokens(text: str) -> list[str]:
    return [form for group in groups(text) for form in group]


@dataclass
class Hit:
    question: str
    answer: str
    url: str
    source: str
    score: float
    overlap: float


class Index:
    def __init__(self, path: Path):
        self.questions: list[str] = []
        self.answers: list[str] = []
        self.urls: list[str] = []
        self.sources: list[str] = []
        self.question_terms: list[set[str]] = []
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._build(path)

    def _build(self, path: Path) -> None:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                record = json.loads(line)
                turns = record.get("turns") or []
                if len(turns) < 2:
                    continue
                question = turns[0]["content"]
                answer = turns[1]["content"]
                doc = len(self.questions)
                self.questions.append(question)
                self.answers.append(answer)
                self.urls.append(record.get("url", ""))
                self.sources.append(record.get("source", ""))

                q_terms = tokens(question)
                self.question_terms.append(set(q_terms))
                counts = Counter(q_terms * QUESTION_WEIGHT + tokens(answer)[:BODY_TERMS])
                self.lengths.append(sum(counts.values()))
                for term, count in counts.items():
                    self.postings[term].append((doc, count))

        self.total = len(self.questions)
        self.avg_length = (sum(self.lengths) / self.total) if self.total else 1.0
        log.info("retrieval index: %d documents, %d terms", self.total, len(self.postings))

    def search(self, query: str, k1: float = 1.5, b: float = 0.75) -> Optional[Hit]:
        asked = groups(query)
        if not asked:
            return None
        wanted = {form for group in asked for form in group}
        scores: dict[int, float] = defaultdict(float)
        for term in wanted:
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (self.total - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc, count in postings:
                norm = count * (k1 + 1) / (
                    count + k1 * (1 - b + b * self.lengths[doc] / self.avg_length))
                scores[doc] += idf * norm
        if not scores:
            return None
        doc = max(scores, key=scores.get)
        found = self.question_terms[doc]
        overlap = sum(1 for group in asked if group & found) / len(asked)
        return Hit(self.questions[doc], self.answers[doc], self.urls[doc],
                   self.sources[doc], scores[doc], overlap)


_index: Optional[Index] = None
_lock = threading.Lock()


def available() -> bool:
    return settings.retrieval_enabled and Path(settings.retrieval_path).exists()


def load() -> Index:
    global _index
    if _index is None:
        with _lock:
            if _index is None:
                _index = Index(Path(settings.retrieval_path))
    return _index


def find(query: str) -> Optional[Hit]:
    if not available():
        return None
    hit = load().search(query)
    if hit is None:
        return None
    if hit.score < settings.retrieval_min_score or hit.overlap < settings.retrieval_min_overlap:
        return None
    asked, found = intents(query), intents(hit.question)
    if asked and found and not (asked & found):
        return None
    return hit
