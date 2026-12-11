"""Stage 6b: supervised fine-tuning (SFT) of the pre-trained model on ChatML dialogues."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import DEFAULT_SYSTEM
from model import ModelConfig, Transformer
from tokenizer import CustomTokenizer

IGNORE_INDEX = -100


class ChatDataset(Dataset):

    def __init__(self, path: Path, tok: CustomTokenizer, max_len: int, system: str = ""):
        self.tok, self.max_len, self.system = tok, max_len, system
        rows = [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]
        self.examples, self.n_dropped = [], 0
        for row in rows:
            ex = self._build(row)
            if len(ex["ids"]) > max_len or not any(l != IGNORE_INDEX for l in ex["labels"]):
                self.n_dropped += 1
                continue
            self.examples.append(ex)

    def __len__(self) -> int:
        return len(self.examples)

    def _encode(self, text: str, learn: bool, ids: list[int], labels: list[int]) -> None:
        piece = self.tok.encode(text, allow_special=True)
        ids.extend(piece)
        labels.extend(piece if learn else [IGNORE_INDEX] * len(piece))

    def __getitem__(self, i: int) -> dict:
        return self.examples[i]

    def _build(self, row: dict) -> dict:
        messages = list(row["messages"])
        if self.system:
            messages.insert(0, {"role": "system", "content": self.system})
        ids: list[int] = []
        labels: list[int] = []
        for turn, msg in enumerate(messages):
            role, content = msg["role"], msg["content"]
            learn = role == "assistant"
            if turn:
                self._encode("\n", False, ids, labels)
            self._encode(f"<|im_start|>{role}\n", False, ids, labels)
            self._encode(content, learn, ids, labels)
            self._encode("<|im_end|>", learn, ids, labels)
        return {"ids": ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
    for row, b in enumerate(batch):
        n = len(b["ids"])
        ids[row, :n] = torch.tensor(b["ids"], dtype=torch.long)
        labels[row, :n] = torch.tensor(b["labels"], dtype=torch.long)
    return ids[:, :-1].contiguous(), labels[:, 1:].contiguous()


def load_base(path: Path, device: torch.device) -> tuple[Transformer, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ckpt["model_config"])
    model = Transformer(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    print(f"base model: {path} (pre-training step {ckpt.get('step', '?')}, "
          f"{model.num_parameters() / 1e6:.1f}M params)")
    return model, ckpt["model_config"]


def save(path: Path, model: Transformer, model_config: dict, step: int, epoch: int,
         best_val: float, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "model_config": model_config, "step": step,
                "epoch": epoch, "best_val": best_val, "sft_args": vars(args)}, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model: Transformer, loader: DataLoader, device, ctx) -> float:
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for x, y in loader:
        n = int((y != IGNORE_INDEX).sum())
        if not n:
            continue
        x, y = x.to(device), y.to(device)
        with ctx:
            _, loss = model(x, targets=y, ignore_index=IGNORE_INDEX)
        total_loss += loss.float().item() * n
        total_tokens += n
    model.train()
    return total_loss / max(1, total_tokens)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="checkpoints/rtx3050/best.pt", help="pre-trained checkpoint")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--data-dir", default="data/sft")
    p.add_argument("--out-dir", default="checkpoints/sft")
    p.add_argument("--system", default=DEFAULT_SYSTEM, help='system prompt ("" to train without one)')
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=50, help="optimizer steps between evaluations")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = args.dtype
    if dtype == "auto":
        dtype = "bfloat16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else (
            "float16" if device.type == "cuda" else "float32")
    ptdtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    ctx = torch.autocast(device.type, dtype=ptdtype) if dtype != "float32" else nullcontext()
    scaler = torch.amp.GradScaler(device.type, enabled=(dtype == "float16"))

    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"VRAM: {free / 2**30:.2f} GB free of {total / 2**30:.2f} GB", flush=True)
        if free / 2**30 < 4.5:
            print("WARNING: less than 4.5 GB free — close games / GPU apps, or lower --batch-size; "
                  "otherwise this run will hit CUDA out of memory", flush=True)

    tok = CustomTokenizer(args.tokenizer)
    model, model_config = load_base(Path(args.base), device)
    if tok.vocab_size > model.cfg.vocab_size:
        sys.exit("tokenizer vocab is larger than the model's — wrong tokenizer for this checkpoint?")
    if args.max_len > model.cfg.max_seq_len:
        args.max_len = model.cfg.max_seq_len

    data_dir = Path(args.data_dir)
    train_set = ChatDataset(data_dir / "train.jsonl", tok, args.max_len, args.system)
    val_set = ChatDataset(data_dir / "val.jsonl", tok, args.max_len, args.system)
    if not len(train_set):
        sys.exit(f"no dialogues in {data_dir/'train.jsonl'} — run data/prepare_sft.py first")
    collate_fn = lambda b: collate(b, tok.pad_id)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
                              num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
                            num_workers=args.num_workers) if len(val_set) else None

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_ratio))
    optimizer = model.configure_optimizer(args.lr, args.weight_decay, (0.9, 0.95), device.type)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cos)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = out_dir / "STOP"
    stop_file.unlink(missing_ok=True)
    log_file = open(out_dir / "sft_log.jsonl", "a", encoding="utf-8")
    print(f"dialogues: {len(train_set)} train / {len(val_set)} val | dtype={dtype} | device={device}\n"
          f"steps: {steps_per_epoch}/epoch x {args.epochs} = {total_steps} (warmup {warmup}) | "
          f"effective batch {args.batch_size * args.grad_accum}", flush=True)

    model.train()
    step, best_val, t0, stopped, oom = 0, float("inf"), time.time(), False, 0
    try:
        for epoch in range(args.epochs):
            optimizer.zero_grad(set_to_none=True)
            for micro, (x, y) in enumerate(train_loader):
                if not int((y != IGNORE_INDEX).sum()):
                    continue
                try:
                    x, y = x.to(device), y.to(device)
                    with ctx:
                        _, loss = model(x, targets=y, ignore_index=IGNORE_INDEX)
                    scaler.scale(loss / args.grad_accum).backward()
                except torch.cuda.OutOfMemoryError:
                    oom += 1
                    optimizer.zero_grad(set_to_none=True)
                    del x, y
                    torch.cuda.empty_cache()
                    if oom in (1, 10, 50):
                        print(f"out of memory on a batch (skipped {oom} so far) — lower "
                              f"--batch-size or --max-len if this keeps happening", flush=True)
                    continue

                if (micro + 1) % args.grad_accum and micro + 1 < len(train_loader):
                    continue
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                for g in optimizer.param_groups:
                    g["lr"] = lr_at(step)
                if torch.isfinite(grad_norm):
                    scaler.step(optimizer)
                    scaler.update()
                elif scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % args.log_every == 0:
                    rec = {"step": step, "epoch": epoch + 1, "loss": round(loss.item(), 4),
                           "ppl": round(math.exp(min(loss.item(), 20)), 2), "lr": lr_at(step),
                           "grad_norm": round(float(grad_norm), 3), "elapsed_s": round(time.time() - t0)}
                    print(f"epoch {epoch + 1}/{args.epochs} step {step:>5}/{total_steps} | "
                          f"loss {rec['loss']:.4f} | ppl {rec['ppl']:>8.2f} | lr {rec['lr']:.2e}", flush=True)
                    log_file.write(json.dumps(rec) + "\n")
                    log_file.flush()

                if val_loader and step % args.eval_every == 0:
                    val = evaluate(model, val_loader, device, ctx)
                    print(f"  VAL loss {val:.4f} | ppl {math.exp(min(val, 20)):.2f}"
                          f"{'  <- best' if val < best_val else ''}", flush=True)
                    log_file.write(json.dumps({"step": step, "val_loss": val}) + "\n")
                    log_file.flush()
                    if val < best_val:
                        best_val = val
                        save(out_dir / "best.pt", model, model_config, step, epoch + 1, best_val, args)

                if stop_file.exists():
                    print(f"stop file found at step {step} — saving and exiting", flush=True)
                    save(out_dir / "last.pt", model, model_config, step, epoch + 1, best_val, args)
                    stop_file.unlink(missing_ok=True)
                    stopped = True
                    break
            if stopped:
                break
            if val_loader:
                val = evaluate(model, val_loader, device, ctx)
                print(f"epoch {epoch + 1} finished | VAL loss {val:.4f} | ppl {math.exp(min(val, 20)):.2f}"
                      f"{'  <- best' if val < best_val else ''}", flush=True)
                log_file.write(json.dumps({"step": step, "epoch": epoch + 1, "val_loss": val}) + "\n")
                log_file.flush()
                if val < best_val:
                    best_val = val
                    save(out_dir / "best.pt", model, model_config, step, epoch + 1, best_val, args)
            elif epoch + 1 == args.epochs:
                save(out_dir / "best.pt", model, model_config, step, epoch + 1, best_val, args)

        save(out_dir / "last.pt", model, model_config, step, args.epochs, best_val, args)
        if oom:
            print(f"note: {oom} batches were skipped because of out-of-memory")
        if train_set.n_dropped:
            print(f"note: {train_set.n_dropped} dialogues did not fit into {args.max_len} tokens and were skipped")
        print(f"done: {step} steps, best val loss {best_val:.4f}\n"
              f"chat with it:  python generate.py --ckpt {out_dir / 'best.pt'}", flush=True)
    except BaseException as e:
        import traceback
        (out_dir / "crash.log").write_text(
            f"{time.strftime('%Y-%m-%d %H:%M:%S')} step {step}\n{traceback.format_exc()}", encoding="utf-8")
        print(f"CRASH at step {step}: {type(e).__name__}: {e}", flush=True)
        raise
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
