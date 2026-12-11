"""Local web chat served by the standard library HTTP server."""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import DEFAULT_SYSTEM, SamplingParams, generate_tokens, load_model, stream_text
from tokenizer import CustomTokenizer

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY = 1 << 20

state: dict = {}
gen_lock = threading.Lock()


def build_prompt(messages: list[dict], mode: str, sp: SamplingParams) -> list[int]:
    tok, model = state["tok"], state["model"]
    if mode == "complete":
        text = messages[-1]["content"] if messages else ""
        ids = tok.encode(text, allow_special=False)
        return ids[-(model.cfg.max_seq_len - sp.max_new_tokens):]
    history = [m for m in messages if m.get("role") in ("system", "user", "assistant") and m.get("content")]
    while True:
        ids = tok.apply_chat_template(history, add_generation_prompt=True)
        if len(ids) + sp.max_new_tokens <= model.cfg.max_seq_len or len(history) <= 1:
            return ids
        drop = 1 if history[0]["role"] != "system" else 2
        history = history[:1] + history[1 + drop:] if history[0]["role"] == "system" else history[drop:]


class Handler(BaseHTTPRequestHandler):
    server_version = "my_custom_llm/0.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _sse(self, event: dict) -> None:
        body = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(b"%X\r\n%s\r\n" % (len(body), body))
        self.wfile.flush()

    def _sse_end(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/info":
            return self._json(200, state["info"])
        rel = "index.html" if path == "/" else path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR)) or not target.is_file():
            return self._json(404, {"error": "not found"})
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/chat":
            return self._json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            return self._json(400, {"error": "bad body size"})
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._json(400, {"error": "invalid JSON"})

        raw = payload.get("params") or {}
        defaults = SamplingParams()
        sp = SamplingParams(
            temperature=max(0.0, min(2.0, float(raw.get("temperature", defaults.temperature)))),
            top_k=max(0, min(1000, int(raw.get("top_k", defaults.top_k)))),
            top_p=max(0.0, min(1.0, float(raw.get("top_p", defaults.top_p)))),
            repetition_penalty=max(1.0, min(2.0, float(raw.get("repetition_penalty", defaults.repetition_penalty)))),
            max_new_tokens=max(1, min(1024, int(raw.get("max_new_tokens", defaults.max_new_tokens)))),
        )
        mode = "complete" if payload.get("mode") == "complete" else "chat"
        messages = payload.get("messages") or []
        if not isinstance(messages, list) or not messages:
            return self._json(400, {"error": "messages required"})

        tok, model = state["tok"], state["model"]
        stop = {tok.eot_id} if mode == "complete" else {tok.im_end_id, tok.eot_id, tok.im_start_id}

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        with gen_lock:
            try:
                prompt = build_prompt(messages, mode, sp)
                self._sse({"type": "start", "prompt_tokens": len(prompt)})
                t0, n = time.time(), 0
                for piece in stream_text(tok, generate_tokens(model, prompt, sp, stop, state["autocast"])):
                    n += 1
                    self._sse({"type": "token", "text": piece})
                dt = time.time() - t0
                self._sse({"type": "done", "tokens": n, "seconds": round(dt, 2),
                           "tokens_per_second": round(n / dt, 1) if dt > 0 else 0})
                self._sse_end()
            except (BrokenPipeError, ConnectionResetError):
                print("client disconnected, generation aborted", flush=True)
            except Exception as e:
                print(f"generation error: {type(e).__name__}: {e}", flush=True)
                try:
                    self._sse({"type": "error", "message": f"{type(e).__name__}: {e}"})
                except OSError:
                    pass


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(root / "demo" / "demo_model.pt"))
    p.add_argument("--tokenizer", default=str(root / "demo" / "demo_tokenizer.json"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    tok = CustomTokenizer(args.tokenizer)
    model = load_model(args.ckpt, device)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) \
        if device.type == "cuda" else __import__("contextlib").nullcontext()

    state.update(model=model, tok=tok, autocast=autocast, info={
        "parameters": model.num_parameters(),
        "parameters_m": round(model.num_parameters() / 1e6, 1),
        "n_layers": model.cfg.n_layers,
        "d_model": model.cfg.d_model,
        "n_heads": model.cfg.n_heads,
        "max_seq_len": model.cfg.max_seq_len,
        "vocab_size": tok.vocab_size,
        "device": str(device),
        "checkpoint": Path(args.ckpt).name,
        "default_system": DEFAULT_SYSTEM,
    })

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\n  Чат доступен: http://{args.host}:{args.port}\n  Ctrl+C — остановить\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("остановлено")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
