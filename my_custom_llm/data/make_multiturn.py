"""Builds multi-turn dialogues by splitting article answers at section headings."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.make_chat_core import (
    GREETING_REPLIES, GREETINGS, THANKS, THANKS_REPLIES,
)

HEADING_RE = re.compile(r"^(?!\d+[.)])(?!Шаг\b).{8,80}(?<![.!…,;:])$")
QUESTION_HEAD_RE = re.compile(
    r"^(как|что|чем|почему|зачем|сколько|какой|какая|какие|какое|когда|где|куда|кто|"
    r"стоит ли|нужно ли|можно ли|надо ли)\b", re.IGNORECASE)

CONTINUE = [
    "а дальше?", "продолжай", "а что дальше?", "подробнее, пожалуйста",
    "расскажи дальше", "а потом?", "дальше что?",
]

RECIPE_NEXT = [
    "а как готовить?", "что дальше делать?", "а сам процесс?",
    "хорошо, а готовить как?", "а дальше?", "как это готовится?",
]

RECIPE_MARK = "Инструкция приготовления:"


def load(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split_article(body: str, min_side: int) -> Optional[tuple[str, str, str]]:
    lines = body.split("\n")
    for index in range(1, len(lines)):
        head = lines[index].strip()
        if not HEADING_RE.match(head):
            continue
        before = "\n".join(lines[:index]).strip()
        after = "\n".join(lines[index:]).strip()
        if len(before) >= min_side and len(after) >= min_side:
            return before, after, head
    return None


def follow_up(head: str, rng: random.Random) -> str:
    if QUESTION_HEAD_RE.match(head):
        text = head.rstrip("?").strip()
        return f"А {text[0].lower()}{text[1:]}?"
    return rng.choice(CONTINUE)


def split_recipe(body: str, min_side: int) -> Optional[tuple[str, str]]:
    at = body.find(RECIPE_MARK)
    if at < 0:
        return None
    before = body[:at].strip()
    after = body[at:].strip()
    if len(before) < min_side or len(after) < min_side:
        return None
    return before, after


def emit(source: str, turns: list[dict]) -> dict:
    text = "\n\n".join(turn["content"] for turn in turns)
    return {"source": source, "text": text, "turns": turns}


def build(rows: list[dict], args: argparse.Namespace, rng: random.Random) -> Iterator[dict]:
    articles = [r for r in rows if r["source"].startswith("howto")]
    recipes = [r for r in rows if r["source"].startswith("recipes")]
    rng.shuffle(articles)
    rng.shuffle(recipes)

    made = 0
    for row in articles:
        if made >= args.max_articles:
            break
        question = row["turns"][0]["content"]
        parts = split_article(row["turns"][1]["content"], args.min_side)
        if parts is None:
            continue
        before, after, head = parts
        if len(before) + len(after) > args.max_total:
            continue
        yield emit("multi:article", [
            {"role": "user", "content": question},
            {"role": "assistant", "content": before},
            {"role": "user", "content": follow_up(head, rng)},
            {"role": "assistant", "content": after},
        ])
        made += 1

    made = 0
    for row in recipes:
        if made >= args.max_recipes:
            break
        question = row["turns"][0]["content"]
        parts = split_recipe(row["turns"][1]["content"], args.min_side)
        if parts is None:
            continue
        before, after = parts
        if len(before) + len(after) > args.max_total:
            continue
        yield emit("multi:recipe", [
            {"role": "user", "content": question},
            {"role": "assistant", "content": before},
            {"role": "user", "content": rng.choice(RECIPE_NEXT)},
            {"role": "assistant", "content": after},
        ])
        made += 1

    pool = [r for r in articles if len(r["turns"][1]["content"]) <= args.max_total]
    for index in range(args.max_chats):
        row = pool[index % len(pool)]
        turns = [
            {"role": "user", "content": rng.choice(GREETINGS)},
            {"role": "assistant", "content": rng.choice(GREETING_REPLIES)},
            {"role": "user", "content": row["turns"][0]["content"]},
            {"role": "assistant", "content": row["turns"][1]["content"]},
        ]
        if rng.random() < 0.5:
            turns += [
                {"role": "user", "content": rng.choice(THANKS)},
                {"role": "assistant", "content": rng.choice(THANKS_REPLIES)},
            ]
        yield emit("multi:chat", turns)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", default="data/raw/dialogues_life.jsonl")
    p.add_argument("--out", default="data/raw/dialogues_multi.jsonl")
    p.add_argument("--min-side", type=int, default=200)
    p.add_argument("--max-total", type=int, default=2400)
    p.add_argument("--max-articles", type=int, default=2600)
    p.add_argument("--max-recipes", type=int, default=2200)
    p.add_argument("--max-chats", type=int, default=900)
    p.add_argument("--seed", type=int, default=5)
    args = p.parse_args()

    rng = random.Random(args.seed)
    rows = load(Path(args.inp))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    with open(out_path, "w", encoding="utf-8") as fh:
        for record in build(rows, args, rng):
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[record["source"]] = counts.get(record["source"], 0) + 1

    print(f"wrote {sum(counts.values())} dialogues to {out_path}")
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {n:6d}  {name}")


if __name__ == "__main__":
    main()
