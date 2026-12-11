"""Conversational dialogue from movie / TV subtitles."""
from __future__ import annotations

import argparse
import asyncio
import gzip
import logging
import re
import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scrapers.base_scraper import BaseScraper, ScraperConfig, _detect_encoding, setup_logging

log = logging.getLogger("subtitles")

OPUS_RU_MONO_URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/ru.txt.gz"

_JUNK_LINE_RE = re.compile(
    r"(субтитр|перевод\s*(и|:)|переведено|синхрониз|релиз|озвуч|translated|subtitle|opensubtitles|"
    r"www\.|http|\.com|\.ru\b|\.org|notabenoid|advertise|реклама|рип\b|rip\b)", re.IGNORECASE)
_SRT_TIME_RE = re.compile(r"^\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}.*$")
_SRT_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}|\{[^}]*\}")
_MUSIC_RE = re.compile(r"^[♪♫#*\s]+|[♪♫#*\s]+$")
_HAS_LETTER_RE = re.compile(r"[а-яёa-z]", re.IGNORECASE)


def clean_sub_line(line: str) -> str:
    line = _SRT_TAG_RE.sub("", line)
    line = _MUSIC_RE.sub("", line).strip()
    line = re.sub(r"^\[.*?\]$|^\(.*?\)$", "", line)
    if not line or not _HAS_LETTER_RE.search(line) or _JUNK_LINE_RE.search(line):
        return ""
    return re.sub(r"^[-–—]\s*", "— ", line)


def chunk_dialogue(lines: Iterator[str], min_lines: int, max_lines: int) -> Iterator[str]:
    buf: list[str] = []
    for raw in lines:
        line = clean_sub_line(raw)
        if not line:
            continue
        if buf and line == buf[-1]:
            continue
        buf.append(line)
        if len(buf) >= max_lines or (len(buf) >= min_lines and line[-1:] in ".!?…"):
            yield "\n".join(buf)
            buf = []
    if len(buf) >= min_lines:
        yield "\n".join(buf)


def parse_srt(text: str) -> Iterator[str]:
    for line in text.replace("\r\n", "\n").split("\n"):
        s = line.strip()
        if not s or s.isdigit() or _SRT_TIME_RE.match(s) or s.startswith("WEBVTT"):
            continue
        yield s


class SubtitlesScraper(BaseScraper):
    source_name = "subtitles"

    def __init__(self, output_dir, cfg, mode: str, url: str = OPUS_RU_MONO_URL, srt_dir: str | None = None,
                 cache_dir: str = "data/downloads", max_bytes: float = float("inf"),
                 min_lines: int = 16, max_lines: int = 60):
        super().__init__(output_dir, cfg)
        self.mode, self.url, self.srt_dir = mode, url, srt_dir
        self.cache_dir = Path(cache_dir)
        self.max_bytes, self.min_lines, self.max_lines = max_bytes, min_lines, max_lines

    def _emit(self, chunks: Iterator[str]) -> bool:
        for chunk in chunks:
            if self.save(chunk) and self.writer.written % 50000 == 0:
                log.info("[subtitles] %d chunks, %.2f GB", self.writer.written, self.writer.bytes_written / 1e9)
            if self.writer.bytes_written >= self.max_bytes:
                log.info("[subtitles] reached size limit")
                return False
        return True

    async def _run_opus(self) -> None:
        dest = self.cache_dir / Path(self.url).name
        if not await self.download_file(self.url, dest):
            raise RuntimeError(f"could not download {self.url}")
        log.info("[subtitles] parsing %s", dest)
        with gzip.open(dest, "rt", encoding="utf-8", errors="replace") as fh:
            self._emit(chunk_dialogue((l.strip() for l in fh), self.min_lines, self.max_lines))

    async def _run_srt(self) -> None:
        files = sorted(p for p in Path(self.srt_dir).rglob("*") if p.suffix.lower() in (".srt", ".vtt"))
        log.info("[subtitles] %d subtitle files", len(files))
        for i, f in enumerate(files):
            key = str(f)
            if key in self.seen:
                continue
            raw = f.read_bytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode(_detect_encoding(raw), errors="replace")
            self.seen.add(key)
            if not self._emit(chunk_dialogue(parse_srt(text), self.min_lines, self.max_lines)):
                break
            if i % 1000 == 0:
                log.info("[subtitles] %d/%d files", i, len(files))

    async def run(self) -> None:
        await (self._run_opus() if self.mode == "opus" else self._run_srt())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["opus", "srt"])
    p.add_argument("--out", default="data/raw")
    p.add_argument("--url", default=OPUS_RU_MONO_URL, help="OPUS monolingual .txt.gz URL")
    p.add_argument("--dir", help="directory with .srt/.vtt files (srt mode)")
    p.add_argument("--cache-dir", default="data/downloads")
    p.add_argument("--max-gb", type=float, default=0, help="stop after writing this many GB (0 = no limit)")
    p.add_argument("--min-lines", type=int, default=16, help="16+ keeps scenes above the 200-char cleaning threshold")
    p.add_argument("--max-lines", type=int, default=60)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    setup_logging(args.verbose)
    if args.mode == "srt" and not args.dir:
        p.error("srt mode requires --dir")

    cfg = ScraperConfig(concurrency=2, respect_robots=False, min_text_chars=150)
    scraper = SubtitlesScraper(args.out, cfg, args.mode, url=args.url, srt_dir=args.dir, cache_dir=args.cache_dir,
                               max_bytes=args.max_gb * 1e9 if args.max_gb else float("inf"),
                               min_lines=args.min_lines, max_lines=args.max_lines)

    async def _go():
        async with scraper:
            await scraper.run()

    asyncio.run(_go())


if __name__ == "__main__":
    main()
