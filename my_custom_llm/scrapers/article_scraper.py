"""Generic sitemap-driven article scraper for everyday-knowledge sites"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import logging
import re
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scrapers.base_scraper import BaseScraper, ScraperConfig, normalize_whitespace, setup_logging

log = logging.getLogger("articles")

try:
    import trafilatura
except ImportError:
    trafilatura = None

_LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.IGNORECASE)


def extract_main_text(html: str, url: str, include_tables: bool = False) -> Optional[str]:
    if trafilatura is not None:
        opts = {"include_comments": False, "include_tables": include_tables}
        if not include_tables:
            opts["favor_precision"] = True
        text = trafilatura.extract(html, url=url, **opts)
        if text:
            return normalize_whitespace(text)
    soup = BeautifulSoup(html, "html.parser")
    for bad in soup.select("script, style, nav, header, footer, aside, form, noscript, .comments, .sidebar, .advert, .ad"):
        bad.decompose()
    best, best_len = None, 0
    for cand in soup.find_all(["article", "main", "div", "section"]):
        plen = sum(len(p.get_text(strip=True)) for p in cand.find_all("p", recursive=False))
        if plen > best_len:
            best, best_len = cand, plen
    if best is None or best_len < 300:
        return None
    title = soup.find("h1")
    parts = [title.get_text(" ", strip=True)] if title else []
    parts += [el.get_text(" ", strip=True) for el in best.find_all(["h2", "h3", "p", "li"])]
    return normalize_whitespace("\n\n".join(p for p in parts if p))


def extract_title(html: str) -> Optional[str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in (soup.find("h1"), soup.find("title")):
        if tag is None:
            continue
        text = normalize_whitespace(tag.get_text(" ", strip=True))
        text = re.split(r"\s+[|—–]\s+", text)[0].strip()
        if text:
            return text
    return None


class ArticleScraper(BaseScraper):
    source_name = "articles"

    def __init__(self, output_dir, cfg, domains: list[str], include: Optional[str], exclude: Optional[str],
                 max_urls: int, source_name: Optional[str] = None, include_tables: bool = False):
        super().__init__(output_dir, cfg, source_name=source_name)
        self.include_tables = include_tables
        self.domains = [d.rstrip("/") for d in domains]
        self.include = re.compile(include) if include else None
        self.exclude = re.compile(exclude) if exclude else None
        self.max_urls = max_urls

    async def _sitemap_roots(self, origin: str) -> list[str]:
        robots = await self.fetch(origin + "/robots.txt")
        roots = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", robots or "")
        return roots or [origin + "/sitemap.xml"]

    async def _read_sitemap(self, url: str) -> str:
        resp = await self.request(url)
        if resp is None:
            return ""
        body = resp.content
        if url.endswith(".gz") or body[:2] == b"\x1f\x8b":
            try:
                body = gzip.decompress(body)
            except OSError:
                return ""
        text = body.decode("utf-8", errors="replace")
        if "<loc>" not in text[:20000].lower():
            kind = "HTML page (likely bot protection)" if "<html" in text[:2000].lower() else "no <loc> entries"
            log.warning("[articles] %s is not a usable sitemap: %s", url, kind)
            return ""
        return text

    async def _collect_urls(self, origin: str) -> list[str]:
        queue, urls, visited = await self._sitemap_roots(origin), [], set()
        while queue and len(urls) < self.max_urls:
            sm = queue.pop()
            if sm in visited:
                continue
            visited.add(sm)
            xml = await self._read_sitemap(sm)
            locs = _LOC_RE.findall(xml)
            if "<sitemapindex" in xml[:2000].lower():
                queue.extend(locs)
                continue
            for u in locs:
                decoded = unquote(u)
                if self.include and not self.include.search(decoded):
                    continue
                if self.exclude and self.exclude.search(decoded):
                    continue
                urls.append(u)
        log.info("[articles] %s: %d candidate URLs", urlsplit(origin).netloc, len(urls))
        return urls[: self.max_urls]

    async def _article(self, url: str) -> None:
        if url in self.seen:
            return
        html = await self.fetch(url)
        self.seen.add(url)
        if html:
            text = extract_main_text(html, url, include_tables=self.include_tables)
            if text:
                self.save(text, source=f"articles:{urlsplit(url).netloc}",
                          extra={"url": url, "title": extract_title(html)})

    async def run(self) -> None:
        if trafilatura is None:
            log.warning("[articles] trafilatura not installed — the BeautifulSoup fallback can lose up to half "
                        "of an article's text (pip install trafilatura)")
        for origin in self.domains:
            urls = await self._collect_urls(origin)
            await self.gather_limited(self._article(u) for u in urls)
            log.info("[articles] %s done, total records %d", origin, self.writer.written)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domains", nargs="+", required=True, help="site origins, e.g. https://example.ru")
    p.add_argument("--include", default=None, help="regex a URL must match")
    p.add_argument("--exclude", default=r"/(tag|tags|author|page|search|login|cart)/", help="regex to skip URLs")
    p.add_argument("--max-urls", type=int, default=50000, help="per domain")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--source-name", default="articles", help="output file stem and seen-log name")
    p.add_argument("--include-tables", action="store_true", help="keep tables (ingredient lists, specs)")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    setup_logging(args.verbose)
    cfg = ScraperConfig(concurrency=args.concurrency, per_host_interval=args.interval, min_text_chars=300)
    scraper = ArticleScraper(args.out, cfg, args.domains, args.include, args.exclude, args.max_urls,
                             source_name=args.source_name, include_tables=args.include_tables)

    async def _go():
        async with scraper:
            await scraper.run()

    asyncio.run(_go())


if __name__ == "__main__":
    main()
