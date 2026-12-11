"""Scores one or more checkpoints against a validation set."""
from __future__ import annotations

import argparse
import math
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import DEFAULT_SYSTEM
from sft import ChatDataset, collate, evaluate
from tokenizer import CustomTokenizer


def parse_ckpts(values: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in values:
        label, _, path = item.partition("=")
        if not label or not path:
            raise SystemExit(f"--ckpt expects LABEL=path, got {item!r}")
        out[label] = path
    return out


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="val.jsonl to score against")
    p.add_argument("--ckpt", action="append", default=[], metavar="LABEL=PATH", required=True)
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    from model import ModelConfig, Transformer

    tok = CustomTokenizer(args.tokenizer)
    device = torch.device(args.device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    ds = ChatDataset(Path(args.data), tok, args.max_len, args.system)
    print(f"{args.data}: {len(ds)} dialogues scored, {ds.n_dropped} too long to score")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=partial(collate, pad_id=tok.pad_id))

    results: list[tuple[str, float]] = []
    for label, path in parse_ckpts(args.ckpt).items():
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = Transformer(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        loss = evaluate(model, loader, device, ctx)
        results.append((label, loss))
        print(f"  {label:<6} loss {loss:.4f} | ppl {math.exp(min(loss, 20)):7.2f}   {path}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(results) == 2:
        (la, a), (lb, b) = results
        better, worse = (la, lb) if a < b else (lb, la)
        print(f"\n{better} fits this set better than {worse} by "
              f"{abs(a - b):.4f} nats ({abs(math.exp(min(a, 20)) - math.exp(min(b, 20))):.2f} ppl)")


if __name__ == "__main__":
    main()
