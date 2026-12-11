"""Measures whether follow-up answers depend on the conversation history."""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import DEFAULT_SYSTEM, SamplingParams, generate_tokens, load_model
from tokenizer import CustomTokenizer

WORD_RE = re.compile(r"[^\W\d_]{4,}")

PROBES = [
    ("Как стирать пуховик?", "Как варить гречку?", "а дальше?"),
    ("Как выбрать арбуз?", "Как почистить ковёр?", "подробнее"),
    ("Как гладить рубашку?", "Как хранить картошку?", "а что дальше?"),
]


def parse_ckpts(values: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in values:
        label, _, path = item.partition("=")
        if not label or not path:
            raise SystemExit(f"--ckpt expects LABEL=path, got {item!r}")
        out[label] = path
    return out


def reply(model, tok, messages, sp, ctx, seed):
    generator = torch.Generator(device=next(model.parameters()).device.type)
    generator.manual_seed(seed)
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": DEFAULT_SYSTEM}] + messages, add_generation_prompt=True)
    stop = {tok.im_end_id, tok.eot_id, tok.im_start_id}
    return tok.decode(list(generate_tokens(model, prompt, sp, stop, ctx, generator))).strip()


def topic_words(text: str) -> set[str]:
    return {w.lower() for w in WORD_RE.findall(text)}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", action="append", default=[], required=True, metavar="LABEL=PATH")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--max-new-tokens", type=int, default=140)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    tok = CustomTokenizer(args.tokenizer)
    device = torch.device(args.device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    sp = SamplingParams(temperature=0.7, max_new_tokens=args.max_new_tokens)

    for label, path in parse_ckpts(args.ckpt).items():
        model = load_model(path, device)
        print(f"\n########## {label}")
        drifts, carries = [], []
        for index, (first_a, first_b, follow) in enumerate(PROBES):
            answers = []
            for opening in (first_a, first_b):
                seed = args.seed + index
                opener = reply(model, tok, [{"role": "user", "content": opening}], sp, ctx, seed)
                answers.append(reply(model, tok, [
                    {"role": "user", "content": opening},
                    {"role": "assistant", "content": opener},
                    {"role": "user", "content": follow},
                ], sp, ctx, seed + 1))
            same = difflib.SequenceMatcher(None, answers[0], answers[1]).ratio()
            carry = len(topic_words(first_a) & topic_words(answers[0])) > 0
            drifts.append(same)
            carries.append(carry)
            print(f'  «{first_a}» + «{follow}»')
            print(f'     -> {answers[0][:150]}')
            print(f'  «{first_b}» + «{follow}»')
            print(f'     -> {answers[1][:150]}')
            print(f'     похожесть ответов {same:.2f} | слова из вопроса в ответе: {"да" if carry else "нет"}')
        print(f"  ИТОГО: средняя похожесть {sum(drifts)/len(drifts):.2f} "
              f"(ниже — лучше) | тему удержал {sum(carries)}/{len(carries)}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
