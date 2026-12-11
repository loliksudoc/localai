from __future__ import annotations

import asyncio
import queue
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .config import ROOT, settings

sys.path.insert(0, str((ROOT / ".." / "my_custom_llm").resolve()))

from generate import SamplingParams, generate_tokens, load_model, stream_text
from tokenizer import CustomTokenizer


@dataclass
class Job:
    prompt_ids: list[int]
    params: SamplingParams
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue
    cancelled: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.monotonic)


class Engine:
    def __init__(self) -> None:
        self.tokenizer = CustomTokenizer(settings.tokenizer)
        self.device = torch.device(settings.device)
        self.model = load_model(str(settings.checkpoint), self.device)
        self.context = (
            torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            if self.device.type == "cuda"
            else nullcontext()
        )
        self.stop_ids = {self.tokenizer.im_end_id, self.tokenizer.eot_id, self.tokenizer.im_start_id}
        self._jobs: queue.Queue[Job] = queue.Queue(maxsize=settings.queue_size)
        self._worker = threading.Thread(target=self._run, name="engine", daemon=True)
        self._worker.start()

    @property
    def info(self) -> dict:
        cfg = self.model.cfg
        return {
            "name": settings.app_name,
            "parameters": self.model.num_parameters(),
            "layers": cfg.n_layers,
            "width": cfg.d_model,
            "context": cfg.max_seq_len,
            "vocabulary": self.tokenizer.vocab_size,
            "queue": self._jobs.qsize(),
        }

    def build_prompt(self, messages: list[dict], system: str) -> list[int]:
        history = ([{"role": "system", "content": system}] if system else []) + messages
        budget = self.model.cfg.max_seq_len - settings.max_new_tokens
        while True:
            ids = self.tokenizer.apply_chat_template(history, add_generation_prompt=True)
            if len(ids) <= budget or len(history) <= 1:
                return ids[-budget:]
            history = history[:1] + history[3:] if history[0]["role"] == "system" else history[2:]

    def submit(self, job: Job) -> bool:
        try:
            self._jobs.put_nowait(job)
            return True
        except queue.Full:
            return False

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job.cancelled.is_set():
                continue
            started = time.monotonic()
            try:
                tokens = generate_tokens(self.model, job.prompt_ids, job.params, self.stop_ids, self.context)
                for piece in stream_text(self.tokenizer, tokens):
                    if job.cancelled.is_set():
                        break
                    if time.monotonic() - started > settings.generation_timeout:
                        self._emit(job, {"type": "error", "reason": "timeout"})
                        break
                    self._emit(job, {"type": "token", "text": piece})
            except Exception:
                self._emit(job, {"type": "error", "reason": "generation_failed"})
            finally:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self._emit(job, {"type": "done"})

    @staticmethod
    def _emit(job: Job, event: dict) -> None:
        if job.loop.is_closed():
            return
        job.loop.call_soon_threadsafe(job.out.put_nowait, event)


engine: Engine | None = None


def start_engine() -> Engine:
    global engine
    if engine is None:
        engine = Engine()
    return engine


def get_engine() -> Engine:
    if engine is None:
        raise RuntimeError("engine is not started")
    return engine
