"""Blind side-by-side answers from two or more checkpoints."""
from __future__ import annotations

import argparse
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import DEFAULT_SYSTEM, SamplingParams, generate_tokens, load_model
from tokenizer import CustomTokenizer

QUESTIONS = [
    "Как убрать накипь в чайнике?",
    "Чем отмыть жир с кухонной плиты?",
    "Как правильно стирать пуховик?",
    "Что делать, если не получается уснуть?",
    "Как приготовить омлет?",
    "Как сварить борщ?",
    "Как выбрать спелый арбуз?",
    "Как избавиться от запаха в холодильнике?",
    "Сколько варить яйца вкрутую?",
    "Как научиться рано вставать?",
    "Чем вывести пятно от красного вина с рубашки?",
    "Как настроить SSH-ключи на сервере?",
]


def parse_ckpts(values: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in values:
        label, _, path = item.partition("=")
        if not label or not path:
            raise SystemExit(f"--ckpt expects LABEL=path, got {item!r}")
        out[label] = path
    return out


def answer(model, tok: CustomTokenizer, question: str, sp: SamplingParams, system: str,
           ctx, seed: int) -> tuple[str, float, int]:
    device = next(model.parameters()).device
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": question}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True)
    stop = {tok.im_end_id, tok.eot_id, tok.im_start_id}
    t0 = time.time()
    ids = list(generate_tokens(model, prompt, sp, stop, ctx, generator))
    return tok.decode(ids).strip(), time.time() - t0, len(ids)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", action="append", default=[], metavar="LABEL=PATH", required=True)
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--questions", default=None, help="file with one question per line")
    p.add_argument("--out", default="data/logs/compare.md")
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--seed", type=int, default=20261031)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpts = parse_ckpts(args.ckpt)
    if args.questions:
        questions = [q.strip() for q in open(args.questions, encoding="utf-8") if q.strip()]
    else:
        questions = list(QUESTIONS)

    tok = CustomTokenizer(args.tokenizer)
    sp = SamplingParams(temperature=args.temperature, max_new_tokens=args.max_new_tokens)
    device = torch.device(args.device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    replies: dict[str, list[tuple[str, float, int]]] = {}
    for label, path in ckpts.items():
        model = load_model(path, device)
        rows = []
        for i, q in enumerate(questions):
            rows.append(answer(model, tok, q, sp, args.system, ctx, args.seed + i))
            print(f"  {label}: {i + 1}/{len(questions)}", end="\r", flush=True)
        replies[label] = rows
        print(f"  {label}: {len(questions)} answers, "
              f"{sum(r[2] for r in rows) / max(1e-6, sum(r[1] for r in rows)):.1f} tok/s")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rng = random.Random(args.seed)
    key: list[tuple[int, list[str]]] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(f"# Слепое сравнение ({len(ckpts)} чекпойнта, temperature {args.temperature})\n\n")
        for i, q in enumerate(questions):
            order = list(ckpts)
            rng.shuffle(order)
            key.append((i + 1, order))
            fh.write(f"## {i + 1}. {q}\n\n")
            for n, label in enumerate(order, 1):
                text, _, ntok = replies[label][i]
                fh.write(f"**Вариант {n}** ({ntok} токенов)\n\n")
                fh.write("\n".join("> " + line if line else ">" for line in text.split("\n")))
                fh.write("\n\n")
        fh.write("---\n\n## Ключ\n\n")
        for n, order in key:
            fh.write(f"{n}. " + ", ".join(f"вариант {i} = {lbl}"
                                          for i, lbl in enumerate(order, 1)) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
