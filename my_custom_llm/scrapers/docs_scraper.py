"""Programming documentation from upstream source repositories (Markdown / reST / gettext)."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import re
import sys
import zipfile
from pathlib import Path
from typing import Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scrapers.base_scraper import BaseScraper, JsonlWriter, ScraperConfig, normalize_whitespace, setup_logging

log = logging.getLogger("docs")

SOURCES: dict[str, dict] = {
    "mdn_ru":      {"url": "https://codeload.github.com/mdn/translated-content/zip/refs/heads/main",
                    "licence": "CC BY-SA 2.5", "include": r"^[^/]+/files/ru/.*\.md$", "lang": "ru"},
    "python_ru":   {"url": "https://codeload.github.com/python/python-docs-ru/zip/refs/heads/3.13",
                    "licence": "PSF", "include": r"\.po$", "lang": "ru"},
    "rust_book_ru": {"url": "https://codeload.github.com/rust-lang-ru/book/zip/refs/heads/master",
                     "licence": "MIT/Apache-2.0", "include": r"/src/.*\.md$", "lang": "mixed"},
    "k8s_ru":      {"url": "https://codeload.github.com/kubernetes/website/zip/refs/heads/main",
                    "licence": "CC BY 4.0", "include": r"/content/ru/.*\.md$", "lang": "ru"},
    "python_en":   {"url": "https://codeload.github.com/python/cpython/zip/refs/heads/main",
                    "licence": "PSF", "include": r"/Doc/.*\.rst$", "lang": "en"},
    "django":      {"url": "https://codeload.github.com/django/django/zip/refs/heads/main",
                    "licence": "BSD-3", "include": r"/docs/.*\.txt$", "lang": "en"},
    "node":        {"url": "https://codeload.github.com/nodejs/node/zip/refs/heads/main",
                    "licence": "MIT", "include": r"/doc/api/.*\.md$", "lang": "en"},
    "react":       {"url": "https://codeload.github.com/reactjs/react.dev/zip/refs/heads/main",
                    "licence": "CC BY 4.0", "include": r"/src/content/.*\.md$", "lang": "en"},
    "vue":         {"url": "https://codeload.github.com/vuejs/docs/zip/refs/heads/main",
                    "licence": "MIT", "include": r"/src/.*\.md$", "lang": "en"},
    "rust_book_en": {"url": "https://codeload.github.com/rust-lang/book/zip/refs/heads/main",
                     "licence": "MIT/Apache-2.0", "include": r"/src/.*\.md$", "lang": "en"},
    "flask":       {"url": "https://codeload.github.com/pallets/flask/zip/refs/heads/main",
                    "licence": "BSD-3", "include": r"/docs/.*\.rst$", "lang": "en"},
    "numpy":       {"url": "https://codeload.github.com/numpy/numpy/zip/refs/heads/main",
                    "licence": "BSD-3", "include": r"/doc/source/.*\.rst$", "lang": "en"},
    "pytorch":     {"url": "https://codeload.github.com/pytorch/pytorch/zip/refs/heads/main",
                    "licence": "BSD-3", "include": r"/docs/source/.*\.rst$", "lang": "en"},
}

_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_REF_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^<>]{0,200}>")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+", re.M)
_MD_EMPH_RE = re.compile(r"(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1", re.S)
_RST_DIRECTIVE_RE = re.compile(r"^\s*\.\.\s+\S+::.*$", re.M)
_RST_ROLE_RE = re.compile(r":[a-zA-Z:+-]+:`([^`]*)`")
_RST_TARGET_RE = re.compile(r"^\s*\.\.\s+_[^:]+:.*$", re.M)
_RST_UNDERLINE_RE = re.compile(r"^[=\-~`^\"'#*+]{3,}\s*$", re.M)
_PO_MSGSTR_RE = re.compile(r'^msgstr\s+"(.*)"\s*$')
_PO_CONT_RE = re.compile(r'^"(.*)"\s*$')
_CODE_BLOCK_RE = re.compile(r"(```.*?```)", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_REF_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s*\S+.*$", re.M)
_RU_RE = re.compile(r"[а-яё]+\s+[а-яё]+\s+[а-яё]+", re.IGNORECASE)


def markdown_to_text(text: str) -> str:
    text = _FRONTMATTER_RE.sub("", text)
    out = []
    for i, part in enumerate(_CODE_BLOCK_RE.split(text)):
        if i % 2:
            out.append(part)
            continue
        part = _HTML_COMMENT_RE.sub("", part)
        part = _MD_IMAGE_RE.sub("", part)
        part = _MD_REF_DEF_RE.sub("", part)
        part = _MD_LINK_RE.sub(r"\1", part)
        part = _MD_REF_RE.sub(r"\1", part)
        part = _HTML_TAG_RE.sub("", part)
        part = _MD_HEADING_RE.sub("", part)
        part = _MD_EMPH_RE.sub(r"\2", part)
        part = part.replace("{{", "").replace("}}", "")
        out.append(part)
    return "".join(out)


def rst_to_text(text: str) -> str:
    text = _RST_TARGET_RE.sub("", text)
    text = _RST_DIRECTIVE_RE.sub("", text)
    text = _RST_ROLE_RE.sub(r"\1", text)
    text = _RST_UNDERLINE_RE.sub("", text)
    text = text.replace("::", ":").replace("``", "`")
    return text


def _po_unescape(s: str) -> str:
    out, i = [], 0
    mapping = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            out.append(mapping.get(s[i + 1], s[i + 1]))
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def po_to_text(text: str) -> str:
    chunks, current, collecting = [], [], False
    for line in text.split("\n"):
        m = _PO_MSGSTR_RE.match(line)
        if m:
            if current:
                chunks.append("".join(current))
            current, collecting = ([m.group(1)] if m.group(1) else []), True
            continue
        if collecting:
            c = _PO_CONT_RE.match(line)
            if c:
                current.append(c.group(1))
                continue
            if current:
                chunks.append("".join(current))
            current, collecting = [], False
    if current:
        chunks.append("".join(current))
    return "\n\n".join(_po_unescape(c) for c in chunks[1:] if len(c) > 40)


def convert(path: str, raw: bytes) -> Optional[str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if path.endswith(".po"):
        text = rst_to_text(po_to_text(text))
    elif path.endswith((".rst", ".txt")):
        text = rst_to_text(text)
    else:
        text = markdown_to_text(text)
    text = normalize_whitespace(text)
    return text if len(text) >= 300 else None


class DocsScraper(BaseScraper):
    source_name = "docs"

    def __init__(self, output_dir, cfg, names: list[str], cache_dir: str = "data/downloads/docs"):
        super().__init__(output_dir, cfg)
        self.names = names
        self.cache_dir = Path(cache_dir)

    async def run(self) -> None:
        for name in self.names:
            src = SOURCES[name]
            dest = self.cache_dir / f"{name}.zip"
            log.info("[docs] %s (%s) -> %s", name, src["licence"], src["url"])
            if not await self.download_file(src["url"], dest):
                log.error("[docs] download failed: %s", name)
                continue
            pattern = re.compile(src["include"])
            kept = before = self.writer.written
            try:
                with zipfile.ZipFile(dest) as zf:
                    members = [m for m in zf.namelist() if pattern.search(m)]
                    log.info("[docs] %s: %d matching files in archive", name, len(members))
                    russian = 0
                    for m in members:
                        try:
                            text = convert(m, zf.read(m))
                        except (zipfile.BadZipFile, OSError, RuntimeError) as e:
                            log.debug("[docs] %s: %s", m, e)
                            continue
                        if text:
                            title = Path(m).stem.replace("-", " ").replace("_", " ")
                            if self.save(f"{title}\n\n{text}", source=f"docs:{name}"):
                                russian += bool(_RU_RE.search(text))
            except zipfile.BadZipFile:
                log.error("[docs] corrupt archive: %s (delete %s and retry)", name, dest)
                continue
            kept = self.writer.written - before
            log.info("[docs] %s: %d documents kept, %d of them Russian (%.0f %%); %.1f MB total so far",
                     name, kept, russian, 100 * russian / max(1, kept), self.writer.bytes_written / 1e6)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw")
    p.add_argument("--cache-dir", default="data/downloads/docs")
    p.add_argument("--only", nargs="+", help="source names (see --list)")
    p.add_argument("--lang", choices=["ru", "en"], help="keep only sources in this language")
    p.add_argument("--list", action="store_true", help="print the source table and exit")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    if args.list:
        print(f"{'name':<14} {'lang':<5} {'licence':<16} url")
        for n, s in SOURCES.items():
            print(f"{n:<14} {s['lang']:<5} {s['licence']:<16} {s['url']}")
        return

    setup_logging(args.verbose)
    names = args.only or [n for n, s in SOURCES.items() if not args.lang or s["lang"] == args.lang]
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        sys.exit(f"unknown sources: {unknown}")

    cfg = ScraperConfig(concurrency=2, respect_robots=False, min_text_chars=300)
    scraper = DocsScraper(args.out, cfg, names, cache_dir=args.cache_dir)

    async def _go():
        async with scraper:
            await scraper.run()

    asyncio.run(_go())


if __name__ == "__main__":
    main()
