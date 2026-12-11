"""Q&A / community-advice scrapers."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urljoin

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scrapers.base_scraper import BaseScraper, ScraperConfig, html_to_text, normalize_whitespace, setup_logging

log = logging.getLogger("forum")

_CYR_RE = re.compile(r"[а-яёА-ЯЁ]")
_LAT_RE = re.compile(r"[a-zA-Z]")


def cyrillic_ratio(text: str) -> float:
    cyr = len(_CYR_RE.findall(text))
    lat = len(_LAT_RE.findall(text))
    return cyr / max(1, cyr + lat)


def _soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")


PIKABU_SELECTORS = {
    "story": "article.story",
    "story_link": "a.story__title-link",
    "title": ".story__title",
    "content": ".story__content-inner",
    "text_block": ".story-block_type_text",
    "comment": ".comment__content",
}
DEFAULT_PIKABU_TAGS = ["Истории из жизни", "Советы", "Вопрос", "Лайфхак", "Отношения", "Психология", "Кулинария", "Дом"]


class PikabuScraper(BaseScraper):
    source_name = "pikabu"
    BASE = "https://pikabu.ru"

    def __init__(self, output_dir, cfg, tags: list[str], pages: int, max_comments: int = 10):
        super().__init__(output_dir, cfg)
        self.tags, self.pages, self.max_comments = tags, pages, max_comments

    async def _listing(self, tag: str, page: int) -> list[str]:
        html = await self.fetch(f"{self.BASE}/tag/{quote(tag)}", params={"page": page})
        if not html:
            return []
        soup = _soup(html)
        links = []
        for art in soup.select(PIKABU_SELECTORS["story"]):
            a = art.select_one(PIKABU_SELECTORS["story_link"])
            if a and a.get("href"):
                links.append(urljoin(self.BASE, a["href"]))
        return links

    async def _story(self, url: str) -> None:
        if url in self.seen:
            return
        html = await self.fetch(url)
        self.seen.add(url)
        if not html:
            return
        soup = _soup(html)
        story = soup.select_one(f"{PIKABU_SELECTORS['story']}[data-story-id]")
        if story is None:
            return
        title_el = story.select_one(PIKABU_SELECTORS["title"])
        title = title_el.get_text(" ", strip=True) if title_el else ""
        blocks = story.select(PIKABU_SELECTORS["text_block"]) or story.select(PIKABU_SELECTORS["content"])
        body = "\n\n".join(t for t in (html_to_text(b) for b in blocks) if t)
        if len(body) < 100:
            return
        comments = []
        for c in soup.select(PIKABU_SELECTORS["comment"])[: self.max_comments]:
            t = html_to_text(c)
            if 20 <= len(t) <= 2000:
                comments.append(t)
        text = f"{title}\n\n{body}"
        if comments:
            text += "\n\nКомментарии:\n" + "\n\n".join(f"— {c}" for c in comments)
        self.save(text)

    async def _crawl_tag(self, tag: str) -> None:
        for page in range(1, self.pages + 1):
            links = await self._listing(tag, page)
            if not links:
                log.info("[pikabu] tag %r exhausted at page %d", tag, page)
                break
            await asyncio.gather(*(self._story(u) for u in links), return_exceptions=True)
            log.info("[pikabu] tag %r page %d: %d stories, total records %d", tag, page, len(links), self.writer.written)

    async def run(self) -> None:
        await asyncio.gather(*(self._crawl_tag(t) for t in self.tags))


class RedditScraper(BaseScraper):

    source_name = "reddit"
    BASE = "https://www.reddit.com"

    def __init__(self, output_dir, cfg, subreddits: list[str], sort: str, max_pages: int,
                 min_answer_score: int = 3, min_cyrillic: float = 0.6):
        super().__init__(output_dir, cfg)
        self.subs, self.sort, self.max_pages = subreddits, sort, max_pages
        self.min_answer_score, self.min_cyrillic = min_answer_score, min_cyrillic

    async def _thread(self, sub: str, post: dict) -> None:
        pid = post["id"]
        if pid in self.seen:
            return
        data = await self.fetch_json(f"{self.BASE}/r/{sub}/comments/{pid}.json",
                                     params={"limit": 50, "depth": 1, "sort": "top", "raw_json": 1})
        self.seen.add(pid)
        if not data or len(data) < 2:
            return
        question = normalize_whitespace(f"{post.get('title', '')}\n\n{post.get('selftext', '')}")
        comments = []
        for child in data[1].get("data", {}).get("children", []):
            c = child.get("data", {})
            body = c.get("body", "")
            if child.get("kind") != "t1" or body in ("[deleted]", "[removed]") or c.get("stickied"):
                continue
            if c.get("author") == "AutoModerator":
                continue
            comments.append((c.get("score", 0), normalize_whitespace(body)))
        comments.sort(key=lambda x: -x[0])
        text = question
        if comments:
            text += "\n\n" + "\n\n".join(f"— {b}" for _, b in comments[:10])
        if cyrillic_ratio(text) < self.min_cyrillic:
            return
        turns = None
        if comments and comments[0][0] >= self.min_answer_score and post.get("is_self"):
            turns = [{"role": "user", "content": question}, {"role": "assistant", "content": comments[0][1]}]
        self.save(text, turns=turns)

    async def _crawl_sub(self, sub: str) -> None:
        after: Optional[str] = None
        for page in range(self.max_pages):
            params = {"limit": 100, "raw_json": 1, "t": "all"}
            if after:
                params["after"] = after
            listing = await self.fetch_json(f"{self.BASE}/r/{sub}/{self.sort}.json", params=params)
            if not listing:
                break
            posts = [c["data"] for c in listing.get("data", {}).get("children", []) if c.get("kind") == "t3"]
            await asyncio.gather(*(self._thread(sub, p) for p in posts if p.get("num_comments", 0) > 0),
                                 return_exceptions=True)
            log.info("[reddit] r/%s page %d: %d posts, total records %d", sub, page + 1, len(posts), self.writer.written)
            after = listing.get("data", {}).get("after")
            if not after:
                break

    async def run(self) -> None:
        for sub in self.subs:
            await self._crawl_sub(sub)


QA_SITES = {
    "otvet_mailru": {
        "url": "https://otvet.mail.ru/question/{id}",
        "selectors": {"title": "h1", "body": "[class*='question'] [class*='text']", "answers": "[class*='answer'] [class*='text']"},
        "wait_selector": "h1",
    },
    "qna_habr": {
        "url": "https://qna.habr.com/q/{id}",
        "selectors": {"title": "h1.question__title", "body": ".question__text", "answers": ".answer__text"},
        "wait_selector": ".question__title",
    },
}


def _jsonld_qapage(soup: BeautifulSoup) -> Optional[tuple[str, list[tuple[int, str]]]]:
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            q = item.get("mainEntity") if item.get("@type") == "QAPage" else item if item.get("@type") == "Question" else None
            if not isinstance(q, dict):
                continue
            name, body = (html_to_text(_soup(q.get(k) or "")) for k in ("name", "text"))
            question = name if body in ("", name) else f"{name}\n\n{body}"
            answers: list[tuple[int, str]] = []
            acc = q.get("acceptedAnswer")
            for a in ([acc] if isinstance(acc, dict) else acc or []):
                answers.append((10**9, a.get("text", "")))
            for a in q.get("suggestedAnswer", []) or []:
                if isinstance(a, dict):
                    answers.append((int(a.get("upvoteCount", 0) or 0), a.get("text", "")))
            answers = [(s, html_to_text(_soup(t))) for s, t in answers if t]
            return question, sorted(answers, key=lambda x: -x[0])
    return None


class QAPageScraper(BaseScraper):
    def __init__(self, output_dir, cfg, site: str, ids: list[int], render_js: bool = False):
        super().__init__(output_dir, cfg, source_name=site)
        self.site = QA_SITES[site]
        self.ids = ids
        self.render_js = render_js

    def _extract(self, html: str) -> Optional[tuple[str, list[str]]]:
        soup = _soup(html)
        parsed = _jsonld_qapage(soup)
        if parsed and parsed[0]:
            return parsed[0], [a for _, a in parsed[1]]
        sel = self.site["selectors"]
        title = soup.select_one(sel["title"])
        body = soup.select_one(sel["body"])
        question = normalize_whitespace(
            f"{title.get_text(' ', strip=True) if title else ''}\n\n{html_to_text(body) if body else ''}")
        answers = [html_to_text(a) for a in soup.select(sel["answers"])]
        return (question, [a for a in answers if a]) if question else None

    async def _question(self, qid: int) -> None:
        key = str(qid)
        if key in self.seen:
            return
        url = self.site["url"].format(id=qid)
        html = await self.fetch(url)
        result = self._extract(html) if html else None
        if (not result or not result[1]) and self.render_js and html is not None:
            html = await self.fetch_rendered(url, wait_selector=self.site.get("wait_selector"))
            result = self._extract(html) if html else None
        self.seen.add(key)
        if not result or not result[1]:
            return
        question, answers = result
        answers = [a for a in answers if 10 <= len(a) <= 4000]
        if not answers or cyrillic_ratio(question + answers[0]) < 0.5:
            return
        text = question + "\n\n" + "\n\n".join(f"— {a}" for a in answers[:8])
        turns = [{"role": "user", "content": question}, {"role": "assistant", "content": answers[0]}]
        self.save(text, turns=turns)

    async def run(self) -> None:
        total = len(self.ids)
        for i in range(0, total, 1000):
            await self.gather_limited(self._question(q) for q in self.ids[i:i + 1000])
            log.info("[%s] %d/%d ids, records %d", self.source_name, min(i + 1000, total), total, self.writer.written)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw", help="output directory for .jsonl files")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--interval", type=float, default=1.0, help="min seconds between requests per host")
    p.add_argument("--no-robots", action="store_true", help="ignore robots.txt (only if you have permission)")
    p.add_argument("--proxy", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("pikabu")
    pk.add_argument("--tags", nargs="+", default=DEFAULT_PIKABU_TAGS)
    pk.add_argument("--pages", type=int, default=100)

    rd = sub.add_parser("reddit")
    rd.add_argument("--subreddits", nargs="+", default=["rusAskReddit", "Pikabu"])
    rd.add_argument("--sort", default="top", choices=["top", "hot", "new"])
    rd.add_argument("--max-pages", type=int, default=10)
    rd.add_argument("--user-agent", required=True, help='e.g. "script:my_custom_llm:0.1 (by /u/yourname)"')

    qa = sub.add_parser("qa")
    qa.add_argument("--site", choices=sorted(QA_SITES), required=True)
    qa.add_argument("--start-id", type=int, required=True)
    qa.add_argument("--end-id", type=int, required=True)
    qa.add_argument("--sample", type=int, default=0, help="randomly sample N ids from the range (0 = all)")
    qa.add_argument("--render-js", action="store_true", help="fallback to Playwright when static HTML has no content")
    qa.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    setup_logging(args.verbose)
    cfg = ScraperConfig(concurrency=args.concurrency, per_host_interval=args.interval,
                        respect_robots=not args.no_robots, proxy=args.proxy)

    if args.cmd == "pikabu":
        scraper = PikabuScraper(args.out, cfg, args.tags, args.pages)
    elif args.cmd == "reddit":
        cfg.fixed_user_agent = args.user_agent
        cfg.per_host_interval = max(cfg.per_host_interval, 6.0)
        cfg.concurrency = 1
        scraper = RedditScraper(args.out, cfg, args.subreddits, args.sort, args.max_pages)
    else:
        ids = list(range(args.start_id, args.end_id + 1))
        if args.sample and args.sample < len(ids):
            ids = random.Random(args.seed).sample(ids, args.sample)
        scraper = QAPageScraper(args.out, cfg, args.site, ids, render_js=args.render_js)

    async def _go():
        async with scraper:
            await scraper.run()

    asyncio.run(_go())


if __name__ == "__main__":
    main()
