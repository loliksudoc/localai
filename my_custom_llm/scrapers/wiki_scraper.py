"""Russian Wikipedia text — general-knowledge share of the corpus."""
from __future__ import annotations

import argparse
import asyncio
import bz2
import logging
import multiprocessing as mp
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scrapers.base_scraper import BaseScraper, JsonlWriter, ScraperConfig, normalize_whitespace, setup_logging

log = logging.getLogger("wiki")

DUMP_URL = "https://dumps.wikimedia.org/ruwiki/latest/ruwiki-latest-pages-articles.xml.bz2"
API_URL = "https://ru.wikipedia.org/w/api.php"
WIKIMEDIA_UA = "my_custom_llm-dataset-builder/0.1 (research; contact: you@example.com)"

_REF_RE = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_FILE_LINK_RE = re.compile(r"\[\[(Файл|File|Изображение|Image|Категория|Category):[^\]]*(\[\[[^\]]*\]\][^\]]*)*\]\]", re.IGNORECASE)
_LEFTOVER_RE = re.compile(r"\{\{[^}]*\}\}|\{\|.*?\|\}", re.DOTALL)
_PAREN_EMPTY_RE = re.compile(r"\(\s*[;,]?\s*\)")
_DISAMBIG_RE = re.compile(r"\{\{\s*(неоднозначность|многозначность|disambig|dab)\b", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")
_JUNK_SECTIONS = {
    "примечания", "литература", "ссылки", "см. также", "источники", "библиография", "галерея",
    "комментарии", "сноски", "внешние ссылки", "дополнительная литература", "фильмография",
    "дискография", "библиография и фильмография", "примечания и источники", "публикации",
}


_MEDIA_LINK_START_RE = re.compile(r"\[\[\s*(Файл|File|Изображение|Image|Категория|Category|Медиа|Media)\s*:", re.IGNORECASE)
_DEBRIS_LINE_RE = re.compile(r"^[\s\]\[\}\{|]*$")


def _remove_media_links(text: str) -> str:
    out, pos = [], 0
    while True:
        m = _MEDIA_LINK_START_RE.search(text, pos)
        if not m:
            out.append(text[pos:])
            return "".join(out)
        out.append(text[pos:m.start()])
        depth, i = 0, m.start()
        while i < len(text) - 1:
            pair = text[i:i + 2]
            if pair == "[[":
                depth += 1
                i += 2
            elif pair == "]]":
                depth -= 1
                i += 2
                if depth == 0:
                    break
            else:
                i += 1
        pos = i if depth == 0 else len(text)


def _strip_tables_and_junk_sections(wikitext: str) -> str:
    out, table_depth, skip_level = [], 0, None
    for line in wikitext.split("\n"):
        s = line.lstrip()
        if s.startswith("{|"):
            table_depth += 1
            continue
        if table_depth:
            if s.startswith("|}"):
                table_depth -= 1
            continue
        m = _HEADING_RE.match(line.strip())
        if m:
            level = len(m.group(1))
            if skip_level is not None and level > skip_level:
                continue
            skip_level = None
            if m.group(2).strip().lower().rstrip(":") in _JUNK_SECTIONS:
                skip_level = level
                continue
            out.append(f"\n{m.group(2).strip()}\n")
            continue
        if skip_level is None:
            out.append(line)
    return "\n".join(out)


def wikitext_full_to_text(title_and_wikitext: tuple[str, str]) -> Optional[str]:
    import mwparserfromhell
    title, wikitext = title_and_wikitext
    body = _strip_tables_and_junk_sections(wikitext)
    body = _remove_media_links(_COMMENT_RE.sub("", _REF_RE.sub("", body)))
    try:
        text = mwparserfromhell.parse(body).strip_code(normalize=True, collapse=True)
    except Exception:
        return None
    text = _PAREN_EMPTY_RE.sub("", _LEFTOVER_RE.sub("", text))
    lines = [l for l in text.split("\n")
             if not re.match(r"^\s*(thumb|мини|right|left|\d+px)\b", l) and not (l.strip() and _DEBRIS_LINE_RE.match(l))]
    text = normalize_whitespace("\n".join(lines))
    if len(text) < 200:
        return None
    return f"{title}\n\n{text}"


def wikitext_lead_to_text(title_and_wikitext: tuple[str, str]) -> Optional[str]:
    import mwparserfromhell
    title, wikitext = title_and_wikitext
    lead = re.split(r"\n==[^=]", wikitext, maxsplit=1)[0]
    lead = _COMMENT_RE.sub("", _REF_RE.sub("", lead))
    lead = _FILE_LINK_RE.sub("", lead)
    try:
        text = mwparserfromhell.parse(lead).strip_code(normalize=True, collapse=True)
    except Exception:
        return None
    text = _LEFTOVER_RE.sub("", text)
    text = _PAREN_EMPTY_RE.sub("", text)
    text = normalize_whitespace(text)
    if len(text) < 200:
        return None
    return f"{title}\n\n{text}"


def iter_dump_pages(path: Path) -> Iterator[tuple[str, str]]:
    opener = bz2.open if path.suffix == ".bz2" else open
    with opener(path, "rb") as fh:
        title, ns, redirect, text = None, None, False, None
        root = None
        for event, elem in ET.iterparse(fh, events=("start", "end")):
            if root is None:
                root = elem
            if event == "start":
                continue
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "title":
                title = elem.text
            elif tag == "ns":
                ns = elem.text
            elif tag == "redirect":
                redirect = True
            elif tag == "text":
                text = elem.text
            elif tag == "page":
                if ns == "0" and not redirect and title and text:
                    yield title, text
                title, ns, redirect, text = None, None, False, None
                root.clear()


class WikiApiScraper(BaseScraper):
    source_name = "wikipedia"

    def __init__(self, output_dir, cfg, n_requests: int):
        super().__init__(output_dir, cfg)
        self.n_requests = n_requests

    async def _batch(self) -> None:
        data = await self.fetch_json(API_URL, params={
            "action": "query", "format": "json", "generator": "random", "grnnamespace": 0, "grnlimit": 20,
            "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 20,
        })
        for page in (data or {}).get("query", {}).get("pages", {}).values():
            extract = page.get("extract", "")
            if extract:
                self.save(f"{page.get('title', '')}\n\n{extract}")

    async def run(self) -> None:
        await self.gather_limited((self._batch() for _ in range(self.n_requests)), batch=32)


def run_dump(dump_path: Path, out_dir: str, workers: int, max_gb: float, full_text: bool = False) -> None:
    writer = JsonlWriter(Path(out_dir) / "wikipedia.jsonl", "wikipedia", min_chars=200)
    limit = max_gb * 1e9 if max_gb else float("inf")
    convert = wikitext_full_to_text if full_text else wikitext_lead_to_text
    log.info("[wiki] mode: %s", "full article text" if full_text else "lead sections only")

    def blocks(size: int = 1024 if full_text else 4096) -> Iterator[list[tuple[str, str]]]:
        block: list[tuple[str, str]] = []
        for title, wikitext in iter_dump_pages(dump_path):
            if _DISAMBIG_RE.search(wikitext) or title.startswith("Список "):
                continue
            block.append((title, wikitext if full_text else re.split(r"\n==[^=]", wikitext, maxsplit=1)[0]))
            if len(block) >= size:
                yield block
                block = []
        if block:
            yield block

    scanned = 0
    with mp.Pool(workers) as pool:
        for block in blocks():
            for text in pool.map(convert, block, chunksize=16 if full_text else 64):
                if text:
                    writer.write(text)
            scanned += len(block)
            log.info("[wiki] %d pages scanned, %d kept, %.2f GB", scanned, writer.written, writer.bytes_written / 1e9)
            if writer.bytes_written >= limit:
                break
    writer.close()
    log.info("[wiki] finished: %d articles, %.2f GB", writer.written, writer.bytes_written / 1e9)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["dump", "api"])
    p.add_argument("--out", default="data/raw")
    p.add_argument("--dump-path", default="data/downloads/ruwiki-latest-pages-articles.xml.bz2")
    p.add_argument("--download", action="store_true", help="download the dump first (resumable)")
    p.add_argument("--download-only", action="store_true", help="download the dump and exit without parsing")
    p.add_argument("--full-text", action="store_true",
                   help="keep whole articles (minus tables / references / navigation sections), not just the lead")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--max-gb", type=float, default=0)
    p.add_argument("--requests", type=int, default=200, help="api mode: number of API calls (20 articles each)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    setup_logging(args.verbose)

    if args.mode == "api":
        cfg = ScraperConfig(concurrency=2, per_host_interval=0.5, respect_robots=False,
                            fixed_user_agent=WIKIMEDIA_UA)
        scraper = WikiApiScraper(args.out, cfg, args.requests)

        async def _go():
            async with scraper:
                await scraper.run()
        asyncio.run(_go())
        return

    dump = Path(args.dump_path)
    if args.download or args.download_only:
        dl = WikiApiScraper(args.out, ScraperConfig(respect_robots=False, fixed_user_agent=WIKIMEDIA_UA), 0)

        async def _dl():
            async with dl:
                return await dl.download_file(DUMP_URL, dump)
        if not asyncio.run(_dl()):
            sys.exit("dump download failed")
        if args.download_only:
            log.info("[wiki] dump saved to %s (%.2f GB)", dump, dump.stat().st_size / 1e9)
            return
    if not dump.exists():
        sys.exit(f"dump not found: {dump} (use --download)")
    run_dump(dump, args.out, args.workers, args.max_gb, full_text=args.full_text)


if __name__ == "__main__":
    main()
