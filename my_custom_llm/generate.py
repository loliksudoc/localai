"""Inference + interactive CLI chat for a trained checkpoint."""
from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ModelConfig, Transformer
from tokenizer import CustomTokenizer

DEFAULT_SYSTEM = ("Ты — дружелюбный и полезный ассистент для повседневной жизни. "
                  "Отвечай по-русски, коротко и по делу.")


@dataclass
class SamplingParams:
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    penalty_window: int = 256
    max_new_tokens: int = 400


def load_model(ckpt_path: str, device: torch.device) -> Transformer:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = Transformer(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    step = ckpt.get("step", "?")
    print(f"loaded {ckpt_path} (step {step}, {model.num_parameters() / 1e6:.1f}M params) on {device}")
    return model


def apply_repetition_penalty(logits: torch.Tensor, recent: torch.Tensor, penalty: float) -> torch.Tensor:
    if penalty == 1.0 or recent.numel() == 0:
        return logits
    ids = torch.unique(recent)
    vals = logits[ids]
    logits[ids] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if 0 < k < logits.size(-1):
        kth = torch.topk(logits, k).values[-1]
        logits[logits < kth] = float("-inf")
    return logits


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = cum - probs > p
    sorted_logits[remove] = float("-inf")
    return torch.full_like(logits, float("-inf")).scatter(0, sorted_idx, sorted_logits)


def sample_next(logits: torch.Tensor, context: torch.Tensor, sp: SamplingParams,
                generator: Optional[torch.Generator] = None) -> int:
    logits = logits.float().clone()
    logits = apply_repetition_penalty(logits, context[-sp.penalty_window:], sp.repetition_penalty)
    if sp.temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / sp.temperature
    logits = top_k_filter(logits, sp.top_k)
    logits = top_p_filter(logits, sp.top_p)
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.inference_mode()
def generate_tokens(model: Transformer, prompt_ids: list[int], sp: SamplingParams, stop_ids: set[int],
                    autocast_ctx=nullcontext(), generator: Optional[torch.Generator] = None) -> Iterator[int]:
    device = next(model.parameters()).device
    max_len = model.cfg.max_seq_len
    budget = min(sp.max_new_tokens, max_len - 1)
    prompt_ids = prompt_ids[-(max_len - budget):] or [0]
    caches = model.new_kv_caches(1)
    context = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    with autocast_ctx:
        logits, _ = model(context[None], kv_caches=caches, start_pos=0, last_only=True)
    pos = len(prompt_ids)
    for _ in range(budget):
        nxt = sample_next(logits[0, -1], context, sp, generator)
        if nxt in stop_ids:
            return
        yield nxt
        context = torch.cat([context, torch.tensor([nxt], device=device)])
        if pos >= max_len:
            return
        with autocast_ctx:
            logits, _ = model(context[-1:][None], kv_caches=caches, start_pos=pos, last_only=True)
        pos += 1


def stream_text(tok: CustomTokenizer, token_iter: Iterator[int]) -> Iterator[str]:
    ids: list[int] = []
    printed = ""
    for t in token_iter:
        ids.append(t)
        text = tok.decode(ids)
        if text.endswith("\ufffd"):
            continue
        yield text[len(printed):]
        printed = text


def parse_set_command(arg: str, sp: SamplingParams) -> None:
    for kv in arg.split():
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        if hasattr(sp, k):
            setattr(sp, k, type(getattr(sp, k))(v))
        else:
            print(f"  unknown parameter: {k}")


def _style(code: str) -> str:
    return code if sys.stdout.isatty() else ""


def chat_loop(model, tok, sp: SamplingParams, system: str, autocast_ctx, generator) -> None:
    stop = {tok.im_end_id, tok.eot_id, tok.im_start_id}
    green, blue, dim, reset = _style("\033[1;32m"), _style("\033[1;34m"), _style("\033[2m"), _style("\033[0m")
    history: list[dict] = []
    print("\nЧат запущен. Команды: /reset /system <текст> /set key=value /params /exit\n")
    while True:
        try:
            user = input(f"{green}Вы:{reset} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.startswith("/"):
            cmd, _, arg = user.partition(" ")
            if cmd in ("/exit", "/quit"):
                break
            elif cmd == "/reset":
                history.clear()
                print("  история очищена")
            elif cmd == "/system":
                system = arg or DEFAULT_SYSTEM
                history.clear()
                print("  системный промпт обновлён, история очищена")
            elif cmd == "/set":
                parse_set_command(arg, sp)
                print(f"  {sp}")
            elif cmd == "/params":
                print(f"  {sp}")
            else:
                print("  неизвестная команда")
            continue

        history.append({"role": "user", "content": user})
        while True:
            msgs = ([{"role": "system", "content": system}] if system else []) + history
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True)
            if len(prompt) + sp.max_new_tokens <= model.cfg.max_seq_len or len(history) <= 1:
                break
            history = history[2:] if len(history) > 2 else history[1:]

        print(f"{blue}Ассистент:{reset} ", end="", flush=True)
        t0, n, reply = time.time(), 0, []
        tokens = generate_tokens(model, prompt, sp, stop, autocast_ctx, generator)

        def counted(it):
            nonlocal n
            for t in it:
                n += 1
                yield t

        try:
            for piece in stream_text(tok, counted(tokens)):
                reply.append(piece)
                print(piece, end="", flush=True)
        except KeyboardInterrupt:
            print(" [прервано]", end="")
        dt = time.time() - t0
        print(f"\n{dim}({n} токенов, {n / max(dt, 1e-6):.1f} ток/с){reset}\n")
        history.append({"role": "assistant", "content": "".join(reply).strip()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/best.pt")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--prompt", default=None, help="raw completion mode (no chat template)")
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--max_new_tokens", type=int, default=400)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device(args.device)
    tok = CustomTokenizer(args.tokenizer)
    model = load_model(args.ckpt, device)
    if tok.vocab_size > model.cfg.vocab_size:
        sys.exit("tokenizer vocab is larger than the model's vocab_size — wrong tokenizer?")

    autocast_ctx = nullcontext()
    if device.type == "cuda":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = torch.autocast("cuda", dtype=dt)
    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=device).manual_seed(args.seed)

    sp = SamplingParams(args.temperature, args.top_k, args.top_p, args.repetition_penalty,
                        max_new_tokens=args.max_new_tokens)

    if args.prompt is not None:
        ids = tok.encode(args.prompt)
        print(args.prompt, end="", flush=True)
        for piece in stream_text(tok, generate_tokens(model, ids, sp, {tok.eot_id}, autocast_ctx, generator)):
            print(piece, end="", flush=True)
        print()
        return
    chat_loop(model, tok, sp, args.system, autocast_ctx, generator)


if __name__ == "__main__":
    main()
