"""Stage 2: clean + quality-filter raw scraped JSONL."""
from __future__ import annotations

import argparse
import html
import json
import multiprocessing as mp
import random
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+|\b[\w.-]+\.(?:ru|com|net|org|рф|su|io|me|info|biz)(?:/\S*)?\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
MENTION_RE = re.compile(r"(?<!\w)@\w{2,}")
HASHTAG_RE = re.compile(r"(?<!\w)#[\w\d_]{2,}")
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^<>]{0,300}>")
SPECIAL_TOKEN_RE = re.compile(r"<\|[a-z_]{2,20}\|>")
EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF"
    "\U0000FE00-\U0000FE0F"
    "\U0001F3FB-\U0001F3FF"
    "\u200d\u20e3\u2300-\u23ff"
    "]+"
)
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2028\u2029\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
REPEAT_PUNCT_RE = re.compile(r"([!?.,:;\-=_*~])\1{3,}")
REPEAT_CHAR_RE = re.compile(r"([^\W\d_])\1{3,}")
MULTISPACE_RE = re.compile(r"[ \t\u00a0]+")
MULTINL_RE = re.compile(r"\n{3,}")
LETTER_RE = re.compile(r"[^\W\d_]")
DIGIT_RE = re.compile(r"\d")
EMPTY_PAREN_RE = re.compile(
    r"\s?\((?:\s|[,;:–—-]|\bили\b|\bor\b|\b(?:англ|нем|фр|лат|исп|итал|греч|др\.-греч|кит|яп|араб|укр|белор|каз|польск)\.)*\)")
SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?])(?![)(\-DРP])")
CYR_RE = re.compile(r"[а-яёА-ЯЁ]")
LAT_RE = re.compile(r"[a-zA-Z]")
WORD_RE = re.compile(r"[^\W\d_]+")

SPAM_LINE_RE = re.compile(
    r"(подпис(ывай|ыва|ать)(тесь|ся)|подписк[аиу] на канал|ставь(те)? лайк|переходи(те)? по ссылке|"
    r"ссылка в (профиле|описании|био)|промокод|казино|ставки на спорт|букмекер|заработ(ок|ать) без вложений|"
    r"пиши(те)? в (личку|лс|директ)|telegram-?канал|телеграм-?канал|наш (канал|паблик)|реклама\b|"
    r"скидк[аи] до \d+ ?%|купить со скидкой|бесплатная доставка|click here|subscribe|follow me)",
    re.IGNORECASE,
)


@dataclass
class FilterConfig:
    min_chars: int = 200
    max_chars: int = 200_000
    min_letter_ratio: float = 0.6
    min_cyrillic_ratio: float = 0.55
    max_dup_line_ratio: float = 0.3
    min_mean_word_len: float = 2.5
    max_mean_word_len: float = 12.0
    max_spam_line_ratio: float = 0.2
    max_replacement_chars: int = 5
    chatml_ratio: float = 0.5


def clean_text(text: str) -> tuple[str, int]:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufffd", "")
    if "&" in text:
        text = html.unescape(text)
    if "<" in text:
        text = SPECIAL_TOKEN_RE.sub(" ", text)
        text = HTML_TAG_RE.sub(" ", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = text.replace("\u0301", "")
    text = CONTROL_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)
    text = REPEAT_PUNCT_RE.sub(lambda m: m.group(1) * 3 if m.group(1) in "!?." else m.group(1), text)
    text = REPEAT_CHAR_RE.sub(r"\1\1\1", text)
    if "(" in text:
        text = EMPTY_PAREN_RE.sub("", text)
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)

    out_lines, spam = [], 0
    for line in text.split("\n"):
        line = MULTISPACE_RE.sub(" ", line).strip()
        if not line:
            out_lines.append("")
            continue
        if SPAM_LINE_RE.search(line):
            spam += 1
            continue
        if not LETTER_RE.search(line) and not DIGIT_RE.search(line):
            continue
        out_lines.append(line)
    text = MULTINL_RE.sub("\n\n", "\n".join(out_lines)).strip()
    return text, spam


def quality_check(text: str, n_spam: int, cfg: FilterConfig) -> Optional[str]:
    n = len(text)
    if n < cfg.min_chars:
        return "too_short"
    if n > cfg.max_chars:
        return "too_long"
    non_space = n - text.count(" ") - text.count("\n")
    letters = len(LETTER_RE.findall(text))
    if letters / max(1, non_space) < cfg.min_letter_ratio:
        return "low_letter_ratio"
    cyr, lat = len(CYR_RE.findall(text)), len(LAT_RE.findall(text))
    if cyr / max(1, cyr + lat) < cfg.min_cyrillic_ratio:
        return "not_russian"
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) >= 5:
        dup = 1 - len(set(lines)) / len(lines)
        if dup > cfg.max_dup_line_ratio:
            return "duplicate_lines"
    if n_spam / max(1, len(lines) + n_spam) > cfg.max_spam_line_ratio:
        return "spam"
    words = WORD_RE.findall(text)
    if words:
        mwl = sum(map(len, words)) / len(words)
        if not (cfg.min_mean_word_len <= mwl <= cfg.max_mean_word_len):
            return "odd_word_length"
    return None


def render_chatml(turns: list[dict]) -> str:
    return "\n".join(f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>" for t in turns)


def process_record(line: str, cfg: FilterConfig, rng: random.Random) -> tuple[Optional[dict], str]:
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        return None, "bad_json"
    raw = rec.get("text") or ""
    if raw.count("\ufffd") > cfg.max_replacement_chars:
        return None, "encoding_garbage"
    source = rec.get("source", "unknown")

    turns = rec.get("turns")
    if turns and rng.random() < cfg.chatml_ratio:
        cleaned_turns = []
        for t in turns:
            c, _ = clean_text(t.get("content", ""))
            if len(c) < 10 or t.get("role") not in ("system", "user", "assistant"):
                cleaned_turns = []
                break
            cleaned_turns.append({"role": t["role"], "content": c})
        if cleaned_turns:
            plain = "\n\n".join(t["content"] for t in cleaned_turns)
            reason = quality_check(plain, 0, FilterConfig(**{**cfg.__dict__, "min_chars": 60}))
            if reason is None:
                return {"source": source, "text": render_chatml(cleaned_turns)}, "ok_chatml"

    text, n_spam = clean_text(raw)
    reason = quality_check(text, n_spam, cfg)
    if reason:
        return None, reason
    return {"source": source, "text": text}, "ok"


def _worker(args: tuple[str, str, FilterConfig, int]) -> tuple[str, Counter]:
    in_path, out_path, cfg, seed = args
    rng = random.Random(seed)
    stats: Counter = Counter()
    with open(in_path, "r", encoding="utf-8", errors="replace") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec, status = process_record(line, cfg, rng)
            stats[status] += 1
            if rec is not None:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["bytes_out"] += len(rec["text"].encode("utf-8"))
    return in_path, stats


def split_large_files(files: list[Path], tmp_dir: Path, max_bytes: int) -> list[Path]:
    shards: list[Path] = []
    for f in files:
        if f.stat().st_size <= max_bytes:
            shards.append(f)
            continue
        tmp_dir.mkdir(parents=True, exist_ok=True)
        idx, size, out = 0, 0, None
        with open(f, "r", encoding="utf-8", errors="replace") as fin:
            for line in fin:
                if out is None or size >= max_bytes:
                    if out:
                        out.close()
                    shard = tmp_dir / f"{f.stem}.part{idx:04d}.jsonl"
                    shards.append(shard)
                    out = open(shard, "w", encoding="utf-8")
                    idx, size = idx + 1, 0
                out.write(line)
                size += len(line)
        if out:
            out.close()
    return shards


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", default="data/raw")
    p.add_argument("--out", default="data/clean")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--shard-mb", type=int, default=256)
    p.add_argument("--min-chars", type=int, default=200)
    p.add_argument("--min-cyrillic", type=float, default=0.55)
    p.add_argument("--chatml-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = FilterConfig(min_chars=args.min_chars, min_cyrillic_ratio=args.min_cyrillic, chatml_ratio=args.chatml_ratio)
    inp, out = Path(args.inp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(inp.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl files in {inp}")
    shards = split_large_files(files, out / "_shards_tmp", args.shard_mb * 2**20)
    jobs = [(str(s), str(out / s.name), cfg, args.seed + i) for i, s in enumerate(shards)]

    total: Counter = Counter()
    with mp.Pool(args.workers) as pool:
        for path, stats in pool.imap_unordered(_worker, jobs):
            total.update(stats)
            kept = stats["ok"] + stats["ok_chatml"]
            print(f"{Path(path).name}: kept {kept}/{sum(v for k, v in stats.items() if k != 'bytes_out')}")

    for s in shards:
        if s.parent.name == "_shards_tmp":
            s.unlink()
    tmp = out / "_shards_tmp"
    if tmp.exists() and not any(tmp.iterdir()):
        tmp.rmdir()

    docs_in = sum(v for k, v in total.items() if k != "bytes_out")
    kept = total["ok"] + total["ok_chatml"]
    print(f"\n=== cleaning summary: kept {kept:,}/{docs_in:,} docs ({total['bytes_out'] / 1e9:.2f} GB) ===")
    for k, v in total.most_common():
        if k != "bytes_out":
            print(f"  {k:<20} {v:>12,}")


if __name__ == "__main__":
    main()
