"""Stage 6a: build the supervised fine-tuning (SFT) set from scraped Q&A pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.clean_corpus import clean_text

CYR_RE = re.compile(r"[а-яёА-ЯЁ]")
LAT_RE = re.compile(r"[a-zA-Z]")
WORD_RE = re.compile(r"[^\W\d_]+")
SPECIAL_RE = re.compile(r"<\|[a-z_]{2,20}\|>")
JUNK_ANSWER_RE = re.compile(
    r"^(спасибо|не знаю|хз|гугл(и|ите)?( в помощь)?|нет|да|ок|ясно|поддерживаю|\+|согласен|"
    r"читай(те)? документацию|загугли(те)?)[.!\s]*$", re.IGNORECASE)


def normalise_key(messages: list[dict]) -> bytes:
    joined = " ".join(message["content"] for message in messages)
    text = re.sub(r"[^\w]+", " ", joined.lower()).strip()
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def cyrillic_ratio(text: str) -> float:
    cyr, lat = len(CYR_RE.findall(text)), len(LAT_RE.findall(text))
    return cyr / max(1, cyr + lat)


def clean_turn(text: str) -> str:
    text = SPECIAL_RE.sub(" ", unicodedata.normalize("NFC", text))
    cleaned, _ = clean_text(text)
    return cleaned


def parse_caps(values: list[str]) -> dict[str, int]:
    caps: dict[str, int] = {}
    for item in values:
        prefix, _, limit = item.rpartition("=")
        if not prefix or not limit.isdigit():
            raise SystemExit(f"--cap expects PREFIX=N, got {item!r}")
        caps[prefix] = int(limit)
    return caps


def cap_group(source: str, caps: dict[str, int]) -> str:
    matches = [p for p in caps if source.startswith(p)]
    return max(matches, key=len) if matches else source


def iter_pairs(in_dir: Path, stems: Optional[list[str]]) -> Iterator[tuple[str, dict]]:
    paths = [in_dir / f"{s}.jsonl" for s in stems] if stems else sorted(in_dir.glob("*.jsonl"))
    for path in paths:
        if not path.exists():
            print(f"  {path} absent, skipped")
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("turns"):
                    yield rec.get("source", path.stem), rec


def build_example(turns: list[dict], cfg: argparse.Namespace,
                  exempt: bool = False) -> tuple[Optional[dict], str]:
    if len(turns) < 2:
        return None, "too_few_turns"
    if len(turns) % 2 or [t.get("role") for t in turns] != ["user", "assistant"] * (len(turns) // 2):
        return None, "bad_turn_order"

    min_q, min_a, min_w = (1, 1, 1) if exempt else (cfg.min_question, cfg.min_answer,
                                                    cfg.min_answer_words)
    messages: list[dict] = []
    for index, turn in enumerate(turns):
        text = clean_turn(turn.get("content", ""))
        if index % 2 == 0:
            if not (min_q <= len(text) <= cfg.max_question):
                return None, "question_length"
        else:
            if not (min_a <= len(text) <= cfg.max_answer):
                return None, "answer_length"
            if not exempt and JUNK_ANSWER_RE.match(text.strip()):
                return None, "junk_answer"
            if len(WORD_RE.findall(text)) < min_w:
                return None, "answer_too_few_words"
        messages.append({"role": turn["role"], "content": text})

    if cyrillic_ratio(" ".join(m["content"] for m in messages)) < cfg.min_cyrillic:
        return None, "not_russian"
    return {"messages": messages}, "ok"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", default="data/raw")
    p.add_argument("--out", default="data/sft")
    p.add_argument("--files", nargs="+", default=None,
                   help="raw file stems to read; default is every *.jsonl in --in")
    p.add_argument("--cap", action="append", default=[], metavar="PREFIX=N",
                   help="keep at most N dialogues whose source starts with PREFIX")
    p.add_argument("--exempt", action="append", default=[], metavar="PREFIX",
                   help="skip the minimum-length filters for sources starting with PREFIX")
    p.add_argument("--repeat", action="append", default=[], metavar="PREFIX=N",
                   help="emit each dialogue of this group N times, applied after dedup; "
                        "loss is per assistant token, so a handful of short replies is "
                        "invisible beside long articles unless it is repeated")
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--max-val", type=int, default=250,
                   help="hard ceiling on the val split; sft.py evaluates all of it every epoch")
    p.add_argument("--min-question", type=int, default=15)
    p.add_argument("--max-question", type=int, default=2000)
    p.add_argument("--min-answer", type=int, default=40)
    p.add_argument("--max-answer", type=int, default=3000)
    p.add_argument("--min-answer-words", type=int, default=8)
    p.add_argument("--min-cyrillic", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    cfg = p.parse_args()

    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.seed)
    caps = parse_caps(cfg.cap)
    seen: set[bytes] = set()
    stats: Counter = Counter()
    available: Counter = Counter()
    pools: dict[str, list[dict]] = {}

    for source, rec in iter_pairs(Path(cfg.inp), cfg.files):
        example, status = build_example(rec["turns"], cfg,
                                        any(source.startswith(p) for p in cfg.exempt))
        stats[status] += 1
        if example is None:
            continue
        key = normalise_key(example["messages"])
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        example["source"] = source

        group = cap_group(source, caps)
        available[group] += 1
        limit = caps.get(group)
        pool = pools.setdefault(group, [])
        if limit is None or len(pool) < limit:
            pool.append(example)
        else:
            slot = rng.randrange(available[group])
            if slot < limit:
                pool[slot] = example

    repeats = parse_caps(cfg.repeat)
    rows = [ex for pool in pools.values() for ex in pool]
    rng.shuffle(rows)
    n_val = min(cfg.max_val, round(len(rows) * cfg.val_fraction))
    val, train = rows[:n_val], rows[n_val:]

    if repeats:
        grown: list[dict] = []
        for ex in train:
            group = cap_group(ex["source"], caps)
            matches = [p for p in repeats if group.startswith(p)]
            grown.extend([ex] * (repeats[max(matches, key=len)] if matches else 1))
        rng.shuffle(grown)
        train = grown
    by_source = Counter(ex["source"] for ex in train)
    rows = train

    for name, split in (("train", train), ("val", val)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for row in split:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_chars = sum(len(m["content"]) for r in train for m in r["messages"])
    print(f"\n=== SFT set: {len(train):,} train / {len(val):,} val dialogues "
          f"({total_chars / 1e6:.1f}M characters) ===")
    print("kept by source:")
    for s, n in by_source.most_common():
        print(f"  {s:<24} {n:>8,}  {n / max(1, len(rows)):6.1%}")
    if caps:
        print("capped groups:")
        for group, limit in caps.items():
            print(f"  {group:<24} {len(pools.get(group, [])):>8,}  of {available[group]:,} available")
    print("dropped:")
    for s, n in stats.most_common():
        if s != "ok":
            print(f"  {s:<20} {n:>8,}")
    if len(train) < 1000:
        print("\nWARNING: fewer than 1,000 dialogues. SFT will teach the chat format but little else — "
              "collect more Q&A pairs with scrapers/forum_scraper.py.")


if __name__ == "__main__":
    main()
