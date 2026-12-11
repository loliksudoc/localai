"""Asynchronous scraping foundation shared by every source-specific scraper."""
from __future__ import annotations

import abc
import asyncio
import hashlib
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

try:
    from charset_normalizer import from_bytes as _cn_from_bytes
except ImportError:
    _cn_from_bytes = None

log = logging.getLogger("scraper")

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:130.0) Gecko/20100101 Firefox/130.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.6 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36 Edg/128.0.0.0",
    "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:129.0) Gecko/20100101 Firefox/129.0",
]

RETRY_STATUSES = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
GIVE_UP_STATUSES = {400, 401, 403, 404, 410, 451}

_WS_RE = re.compile(r"[ \t\u00a0\u2000-\u200b]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _detect_encoding(content: bytes) -> str:
    if _cn_from_bytes is None:
        return "utf-8"
    best = _cn_from_bytes(content[:65536]).best()
    return best.encoding if best is not None else "utf-8"


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()


def html_to_text(node) -> str:
    for bad in node.select("script, style, noscript, iframe, svg, form, button"):
        bad.decompose()
    for br in node.find_all("br"):
        br.replace_with("\n")
    return normalize_whitespace(node.get_text("\n"))


@dataclass
class ScraperConfig:
    concurrency: int = 8
    per_host_interval: float = 1.0
    max_retries: int = 5
    backoff_base: float = 1.5
    backoff_max: float = 120.0
    timeout: float = 30.0
    respect_robots: bool = True
    fixed_user_agent: Optional[str] = None
    proxy: Optional[str] = None
    min_text_chars: int = 200
    extra_headers: dict = field(default_factory=dict)


class HostRateLimiter:

    def __init__(self, interval: float):
        self.interval = interval
        self._next_slot: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def wait(self, host: str) -> None:
        async with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot.get(host, 0.0))
            self._next_slot[host] = slot + self.interval
        delay = slot - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

    def penalize(self, host: str, seconds: float) -> None:
        self._next_slot[host] = max(self._next_slot.get(host, 0.0), time.monotonic() + seconds)


class JsonlWriter:

    def __init__(self, path: Path, source: str, min_chars: int):
        self.path = path
        self.source = source
        self.min_chars = min_chars
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")
        self._hashes: set[bytes] = set()
        self.written = 0
        self.bytes_written = 0

    def write(self, text: str, turns: Optional[list[dict]] = None, source: Optional[str] = None,
              extra: Optional[dict] = None) -> bool:
        text = normalize_whitespace(text)
        if len(text) < self.min_chars:
            return False
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
        if digest in self._hashes:
            return False
        self._hashes.add(digest)
        rec: dict[str, Any] = {"source": source or self.source, "text": text}
        if turns:
            rec["turns"] = turns
        if extra:
            rec.update({k: v for k, v in extra.items() if v})
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        self._fh.write(line)
        self.written += 1
        self.bytes_written += len(line.encode("utf-8"))
        if self.written % 200 == 0:
            self._fh.flush()
        return True

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()


class SeenLog:

    def __init__(self, path: Path):
        self.path = path
        self._seen: set[str] = set()
        if path.exists():
            self._seen.update(l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip())
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def __contains__(self, key: str) -> bool:
        return key in self._seen

    def add(self, key: str) -> None:
        if key not in self._seen:
            self._seen.add(key)
            self._fh.write(key + "\n")

    def close(self) -> None:
        self._fh.close()


class BaseScraper(abc.ABC):

    source_name: str = "base"

    def __init__(self, output_dir: str | Path, config: Optional[ScraperConfig] = None, source_name: Optional[str] = None):
        self.cfg = config or ScraperConfig()
        if source_name:
            self.source_name = source_name
        out = Path(output_dir)
        self.writer = JsonlWriter(out / f"{self.source_name}.jsonl", self.source_name, self.cfg.min_text_chars)
        self.seen = SeenLog(out / ".state" / f"{self.source_name}.seen")
        self.semaphore = asyncio.Semaphore(self.cfg.concurrency)
        self.rate = HostRateLimiter(self.cfg.per_host_interval)
        self.client: Optional[httpx.AsyncClient] = None
        self._robots: dict[str, Optional[RobotFileParser]] = {}
        self._robots_lock = asyncio.Lock()
        self._pw = None
        self._browser = None
        self.stats = {"requests": 0, "ok": 0, "retries": 0, "failed": 0, "robots_blocked": 0}

    async def __aenter__(self) -> "BaseScraper":
        try:
            import h2
            http2 = True
        except ImportError:
            http2 = False
        self.client = httpx.AsyncClient(
            http2=http2,
            follow_redirects=True,
            timeout=httpx.Timeout(self.cfg.timeout),
            limits=httpx.Limits(max_connections=self.cfg.concurrency * 2,
                                max_keepalive_connections=self.cfg.concurrency),
            default_encoding=_detect_encoding,
            proxy=self.cfg.proxy,
        )
        return self

    async def __aexit__(self, *exc) -> None:
        if self.client is not None:
            await self.client.aclose()
        if self._browser is not None:
            await self._browser.close()
        if self._pw is not None:
            await self._pw.stop()
        self.writer.close()
        self.seen.close()
        log.info("[%s] done: %s | records=%d (%.1f MB)", self.source_name, self.stats,
                 self.writer.written, self.writer.bytes_written / 1e6)

    def _headers(self) -> dict[str, str]:
        h = {
            "User-Agent": self.cfg.fixed_user_agent or random.choice(USER_AGENTS),
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.6,en;q=0.4",
        }
        h.update(self.cfg.extra_headers)
        return h

    async def _allowed_by_robots(self, url: str) -> bool:
        if not self.cfg.respect_robots:
            return True
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        async with self._robots_lock:
            if origin not in self._robots:
                rp: Optional[RobotFileParser] = RobotFileParser()
                try:
                    r = await self.client.get(origin + "/robots.txt", headers=self._headers())
                    if r.status_code == 200:
                        rp.parse(r.text.splitlines())
                    elif r.status_code in (401, 403):
                        rp.disallow_all = True
                    else:
                        rp = None
                except httpx.HTTPError:
                    rp = None
                self._robots[origin] = rp
        rp = self._robots[origin]
        ua = self.cfg.fixed_user_agent or "*"
        return True if rp is None else rp.can_fetch(ua, url)

    def _backoff(self, attempt: int, retry_after: Optional[str]) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.cfg.backoff_max)
            except ValueError:
                pass
        delay = self.cfg.backoff_base * (2 ** attempt)
        return min(delay, self.cfg.backoff_max) * random.uniform(0.75, 1.25)

    async def request(self, url: str, params: Optional[dict] = None) -> Optional[httpx.Response]:
        assert self.client is not None, "use `async with scraper:`"
        if not await self._allowed_by_robots(url):
            self.stats["robots_blocked"] += 1
            log.debug("robots.txt disallows %s", url)
            return None
        host = urlsplit(url).netloc
        async with self.semaphore:
            for attempt in range(self.cfg.max_retries + 1):
                await self.rate.wait(host)
                self.stats["requests"] += 1
                try:
                    resp = await self.client.get(url, params=params, headers=self._headers())
                except (httpx.TransportError, httpx.TimeoutException) as e:
                    delay = self._backoff(attempt, None)
                    log.debug("transport error %s on %s, retry in %.1fs", type(e).__name__, url, delay)
                else:
                    if resp.status_code == 200:
                        self.stats["ok"] += 1
                        return resp
                    if resp.status_code in GIVE_UP_STATUSES:
                        log.debug("HTTP %d (permanent) %s", resp.status_code, url)
                        self.stats["failed"] += 1
                        return None
                    if resp.status_code not in RETRY_STATUSES:
                        log.debug("HTTP %d (unexpected) %s", resp.status_code, url)
                        self.stats["failed"] += 1
                        return None
                    delay = self._backoff(attempt, resp.headers.get("Retry-After"))
                    if resp.status_code == 429:
                        self.rate.penalize(host, delay)
                    log.debug("HTTP %d on %s, retry %d in %.1fs", resp.status_code, url, attempt + 1, delay)
                if attempt < self.cfg.max_retries:
                    self.stats["retries"] += 1
                    await asyncio.sleep(delay)
        self.stats["failed"] += 1
        log.warning("giving up on %s", url)
        return None

    async def fetch(self, url: str, params: Optional[dict] = None) -> Optional[str]:
        resp = await self.request(url, params)
        return resp.text if resp is not None else None

    async def fetch_json(self, url: str, params: Optional[dict] = None) -> Optional[Any]:
        resp = await self.request(url, params)
        if resp is None:
            return None
        try:
            return resp.json()
        except (json.JSONDecodeError, ValueError):
            log.debug("invalid JSON from %s", url)
            return None

    async def fetch_rendered(self, url: str, wait_selector: Optional[str] = None, timeout_ms: int = 20000) -> Optional[str]:
        if not await self._allowed_by_robots(url):
            self.stats["robots_blocked"] += 1
            return None
        if self._browser is None:
            from playwright.async_api import async_playwright
            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(headless=True)
        host = urlsplit(url).netloc
        async with self.semaphore:
            for attempt in range(self.cfg.max_retries + 1):
                await self.rate.wait(host)
                self.stats["requests"] += 1
                page = await self._browser.new_page(user_agent=self._headers()["User-Agent"],
                                                    extra_http_headers={"Accept-Language": "ru-RU,ru;q=0.9"})
                try:
                    resp = await page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
                    status = resp.status if resp else 0
                    if status in GIVE_UP_STATUSES:
                        self.stats["failed"] += 1
                        return None
                    if status == 200:
                        if wait_selector:
                            await page.wait_for_selector(wait_selector, timeout=timeout_ms)
                        self.stats["ok"] += 1
                        return await page.content()
                except Exception as e:
                    log.debug("render error %s on %s", e, url)
                finally:
                    await page.close()
                if attempt < self.cfg.max_retries:
                    self.stats["retries"] += 1
                    await asyncio.sleep(self._backoff(attempt, None))
        self.stats["failed"] += 1
        return None

    async def download_file(self, url: str, dest: Path, chunk_size: int = 1 << 20) -> bool:
        assert self.client is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        if dest.exists():
            log.info("already downloaded: %s", dest)
            return True
        for attempt in range(self.cfg.max_retries + 1):
            offset = part.stat().st_size if part.exists() else 0
            headers = self._headers()
            if offset:
                headers["Range"] = f"bytes={offset}-"
            try:
                async with self.client.stream("GET", url, headers=headers, timeout=None) as r:
                    if r.status_code == 416:
                        break
                    if r.status_code not in (200, 206):
                        if r.status_code in GIVE_UP_STATUSES:
                            log.error("download failed HTTP %d: %s", r.status_code, url)
                            return False
                        raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                    mode = "ab" if r.status_code == 206 else "wb"
                    total = int(r.headers.get("Content-Length", 0)) + (offset if mode == "ab" else 0)
                    done = offset if mode == "ab" else 0
                    last_log = time.monotonic()
                    with open(part, mode) as fh:
                        async for chunk in r.aiter_bytes(chunk_size):
                            fh.write(chunk)
                            done += len(chunk)
                            if time.monotonic() - last_log > 10:
                                pct = f"{100 * done / total:.1f}%" if total else "?"
                                log.info("downloading %s: %.1f MB (%s)", dest.name, done / 1e6, pct)
                                last_log = time.monotonic()
                break
            except (httpx.HTTPError, OSError) as e:
                delay = self._backoff(attempt, None)
                log.warning("download interrupted (%s), resuming in %.1fs", e, delay)
                await asyncio.sleep(delay)
        else:
            return False
        part.replace(dest)
        return True

    def save(self, text: str, turns: Optional[list[dict]] = None, source: Optional[str] = None,
             extra: Optional[dict] = None) -> bool:
        return self.writer.write(text, turns=turns, source=source, extra=extra)

    async def gather_limited(self, coros, batch: int = 256) -> None:
        async def _drain(tasks: list) -> None:
            for res in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(res, Exception):
                    log.warning("task failed: %r", res)
            self.writer._fh.flush()

        pending: list = []
        for c in coros:
            pending.append(asyncio.ensure_future(c))
            if len(pending) >= batch:
                await _drain(pending)
                pending.clear()
        if pending:
            await _drain(pending)

    @abc.abstractmethod
    async def run(self) -> None: ...


def setup_logging(verbose: bool = False) -> None:
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
