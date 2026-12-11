"""Converts scraped how-to articles and recipes into question and answer pairs."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.clean_corpus import clean_text

QUESTION_START_RE = re.compile(
    r"^(как|что|чего|чем|почему|отчего|зачем|сколько|какой|какая|какие|какое|каких|каким|"
    r"когда|где|куда|откуда|кто|стоит ли|нужно ли|можно ли|надо ли|правда ли|вредно ли|"
    r"полезно ли|опасно ли)\b", re.IGNORECASE)

RECIPE_PROMPTS = (
    "Как приготовить: {title}",
    "Рецепт: {title}",
    "Расскажи, как готовить: {title}",
)

HEADER_RE = re.compile(
    r"^(ингредиенты|инструкция приготовления|приготовление|способ приготовления|шаги)\s*:?\s*$",
    re.IGNORECASE)

NOISE_LINE_RE = re.compile(
    r"^(автор рецепта|энергетическая ценность|калорийность|белки|жиры|углеводы|"
    r"время приготовления|\(?требуется ваше участие\)?|этот рецепт в статьях|"
    r"читайте также|читайте по теме|читайте по ссылке|реклама|поделиться|обложка|фото|"
    r"источник|смотрите также|что ещё почитать|что еще почитать|подпишитесь|"
    r"подписывайтесь|материал впервые|этот материал|теги)", re.IGNORECASE)

SELF_REF_RE = re.compile(
    r"(лайфхакер|\beda\.ru\b|редакци[яию]|в этой статье|в нашей подборке|"
    r"наш[аи][ехй]? (?:сайт|подборк)|по ссылке|в комментариях)", re.IGNORECASE)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")

NARRATIVE_TITLE_RE = re.compile(
    r"^(как|что|почему|зачем|сколько)\s+(я|мы|мне|меня|нас|нам)\b", re.IGNORECASE)

FIRST_PERSON_RE = re.compile(r"\b(я|мне|меня|мной|мы|нас|нам|нами)\b", re.IGNORECASE)
WORDS_RE = re.compile(r"[^\W\d_]+")
GLUED_COLON_RE = re.compile(r":(?=\d)")

TABLE_ROW_RE = re.compile(r"^\|\s*(.*?)\s*\|\s*(.*?)\s*\|?\s*$")
STEP_RE = re.compile(r"^[-*]\s*(\d+)(?=\S)")
BULLET_RE = re.compile(r"^[-*]\s+")
TOOLS_RE = re.compile(r"\s*Инструменты\s+\S.*$")
SENTENCE_END_RE = re.compile(r"[.!?…](?=\s|$)")
QUANTITY_RE = re.compile(
    r"\d+[,.]?\d*\s*(г|гр|кг|мл|л|шт|штук|ст\.?\s*л|ч\.?\s*л|зубчик|щепот|стакан|пучок|банк)",
    re.IGNORECASE)
MULTISPACE_RE = re.compile(r"[ \t]{2,}")


def iter_records(in_dir: Path, stems: list[str]) -> Iterator[tuple[str, dict]]:
    for stem in stems:
        path = in_dir / f"{stem}.jsonl"
        if not path.exists():
            print(f"  {path} absent, skipped")
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    yield stem, json.loads(line)
                except json.JSONDecodeError:
                    continue


def tidy_title(title: str) -> str:
    title = MULTISPACE_RE.sub(" ", title).strip().strip("«»\"' ")
    return title.rstrip(" .:;,")


def first_person_share(body: str) -> float:
    words = WORDS_RE.findall(body)
    if not words:
        return 1.0
    return len(FIRST_PERSON_RE.findall(body)) / len(words)


def make_question(title: str, stem: str) -> Optional[str]:
    if NARRATIVE_TITLE_RE.match(title):
        return None
    if QUESTION_START_RE.match(title):
        return title if title.endswith("?") else title + "?"
    if stem == "recipes":
        return RECIPE_PROMPTS[len(title) % len(RECIPE_PROMPTS)].format(title=title)
    return None


def tidy_body(text: str, title: str) -> str:
    lines: list[str] = []
    for raw in text.split("\n"):
        line = MULTISPACE_RE.sub(" ", raw).strip()
        if not line:
            continue
        row = TABLE_ROW_RE.match(line)
        if row:
            name, qty = row.group(1).strip(), row.group(2).strip()
            if not name:
                continue
            lines.append(f"{name} — {qty}" if qty else name)
            continue
        if NOISE_LINE_RE.match(line):
            continue
        line = GLUED_COLON_RE.sub(": ", TOOLS_RE.sub("", line).strip())
        if HEADER_RE.match(line):
            lines.append(HEADER_RE.sub(lambda m: m.group(1).capitalize() + ":", line))
            continue
        line = STEP_RE.sub(lambda m: f"{m.group(1)}. ", line)
        line = BULLET_RE.sub("", line)
        if line and line.casefold() != title.casefold():
            lines.append(line)

    kept: list[str] = []
    for i, line in enumerate(lines):
        if line.endswith(":") and HEADER_RE.match(line.rstrip(":")):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if not nxt or (nxt.endswith(":") and HEADER_RE.match(nxt.rstrip(":"))):
                continue
        kept.append(line)
    return "\n".join(kept).strip()


def strip_self_reference(body: str, max_hits: int) -> Optional[str]:
    hits = 0
    lines: list[str] = []
    for line in body.split("\n"):
        parts = SENTENCE_SPLIT_RE.split(line)
        keep = []
        for part in parts:
            if SELF_REF_RE.search(part):
                hits += 1
                continue
            keep.append(part)
        if hits > max_hits:
            return None
        line = " ".join(keep).strip()
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def trim_to(body: str, limit: int) -> str:
    if len(body) <= limit:
        return body
    head = body[:limit]
    ends = [m.end() for m in SENTENCE_END_RE.finditer(head)]
    pos = max(head.rfind("\n"), ends[-1] if ends else -1)
    return head[:pos].rstrip() if pos > limit // 2 else ""


def count_steps(body: str) -> int:
    return len(re.findall(r"(?m)^\d+\.\s", body))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", default="data/raw")
    p.add_argument("--out", default="data/raw/dialogues_life.jsonl")
    p.add_argument("--stems", nargs="+", default=["howto", "recipes"])
    p.add_argument("--min-title", type=int, default=12)
    p.add_argument("--max-title", type=int, default=120)
    p.add_argument("--min-answer", type=int, default=220)
    p.add_argument("--max-answer", type=int, default=1400)
    p.add_argument("--max-recipe", type=int, default=2600)
    p.add_argument("--max-self-ref", type=int, default=2,
                   help="self-mentions of the publisher above which the article is promotional")
    p.add_argument("--max-first-person", type=float, default=0.02,
                   help="share of I/we pronouns above which an answer is a personal story")
    args = p.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    drops: dict[str, int] = {}
    kept_by_stem: dict[str, int] = {}
    seen_titles: set[str] = set()

    def drop(reason: str) -> None:
        drops[reason] = drops.get(reason, 0) + 1

    with open(out_path, "w", encoding="utf-8") as out:
        for stem, rec in iter_records(Path(args.inp), args.stems):
            title = tidy_title(rec.get("title") or "")
            if not (args.min_title <= len(title) <= args.max_title):
                drop("title_length")
                continue
            key = re.sub(r"[^\w]+", " ", title.casefold()).strip()
            if key in seen_titles:
                drop("duplicate_title")
                continue

            question = make_question(title, stem)
            if question is None:
                drop("title_not_a_question")
                continue

            body, _ = clean_text(tidy_body(rec.get("text") or "", title))
            body = strip_self_reference(body.strip(), args.max_self_ref)
            if body is None:
                drop("publisher_self_promotion")
                continue
            if stem == "recipes":
                if not QUANTITY_RE.search(body):
                    drop("recipe_without_quantities")
                    continue
                if count_steps(body) < 2:
                    drop("recipe_without_steps")
                    continue
                if len(body) > args.max_recipe:
                    drop("recipe_too_long")
                    continue
            else:
                body = trim_to(body, args.max_answer)
            if len(body) < args.min_answer:
                drop("answer_too_short")
                continue
            if first_person_share(body) > args.max_first_person:
                drop("personal_story")
                continue

            seen_titles.add(key)
            kept_by_stem[stem] = kept_by_stem.get(stem, 0) + 1
            url = rec.get("url") or ""
            host = urlsplit(url).netloc or stem
            out.write(json.dumps({
                "source": f"{stem}:{host}",
                "url": url,
                "title": title,
                "text": f"{question}\n\n{body}",
                "turns": [{"role": "user", "content": question},
                          {"role": "assistant", "content": body}],
            }, ensure_ascii=False) + "\n")

    total = sum(kept_by_stem.values())
    print(f"\nwrote {total} dialogues to {out_path}")
    for stem, n in sorted(kept_by_stem.items()):
        print(f"  {n:6d}  {stem}")
    if drops:
        print("dropped:")
        for reason, n in sorted(drops.items(), key=lambda kv: -kv[1]):
            print(f"  {n:6d}  {reason}")


if __name__ == "__main__":
    main()
