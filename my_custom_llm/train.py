"""Pre-training loop for the Mini-LLaMA model."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ModelConfig, Transformer


@dataclass
class TrainConfig:
    data_dir: str = "data/tokens"
    out_dir: str = "checkpoints"
    resume: str = "auto"
    vocab_size: int = 32000
    max_seq_len: int = 2048
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    seq_len: int = 2048
    batch_size: int = 8
    grad_accum_steps: int = 8
    max_steps: int = 50_000
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1000
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    dtype: str = "auto"
    compile: bool = False
    grad_checkpointing: bool = False
    num_workers: int = 2
    seed: int = 1337
    max_bad_steps: int = 25
    max_rollbacks: int = 3
    rollback_lr_factor: float = 0.5
    log_interval: int = 10
    eval_interval: int = 1000
    eval_batches: int = 50
    ckpt_interval: int = 1000
    keep_last: int = 3

    def model_config(self) -> ModelConfig:
        return ModelConfig(vocab_size=self.vocab_size, max_seq_len=self.max_seq_len, d_model=self.d_model,
                           n_layers=self.n_layers, n_heads=self.n_heads, norm_eps=self.norm_eps,
                           dropout=self.dropout, tie_embeddings=self.tie_embeddings)


def parse_config() -> TrainConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="JSON file with TrainConfig fields")
    for f in dataclasses.fields(TrainConfig):
        if f.type in ("bool", bool):
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes", "y"), default=None)
        elif f.type in ("tuple", tuple):
            p.add_argument(f"--{f.name}", type=float, nargs="+", default=None)
        else:
            typ = {"int": int, "float": float, "str": str}.get(str(f.type), str)
            p.add_argument(f"--{f.name}", type=typ, default=None)
    args = p.parse_args()
    values = {}
    if args.config:
        values.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    values.update({k: v for k, v in vars(args).items() if v is not None and k != "config"})
    if "betas" in values:
        values["betas"] = tuple(values["betas"])
    unknown = set(values) - {f.name for f in dataclasses.fields(TrainConfig)}
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    cfg = TrainConfig(**values)
    if cfg.seq_len > cfg.max_seq_len:
        raise SystemExit("seq_len must be <= max_seq_len")
    return cfg


class MemmapTokenDataset(IterableDataset):

    def __init__(self, path: str, seq_len: int, batch_size: int, seed: int,
                 rank: int = 0, world_size: int = 1, batches_consumed: int = 0):
        super().__init__()
        self.path, self.seq_len, self.batch_size, self.seed = path, seq_len, batch_size, seed
        self.rank, self.world_size, self.batches_consumed = rank, world_size, batches_consumed
        n_tokens = os.path.getsize(path) // 2
        self.n_chunks = (n_tokens - 1) // seq_len
        if self.n_chunks < world_size * 8:
            raise ValueError(f"{path}: only {n_tokens} tokens — far too few for seq_len={seq_len}")

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        data = np.memmap(self.path, dtype=np.uint16, mode="r")
        info = get_worker_info()
        pid, nw = (info.id, info.num_workers) if info else (0, 1)
        wid = (pid + self.batches_consumed) % nw
        shard, n_shards = self.rank * nw + wid, self.world_size * nw
        my_batches = self.batches_consumed // nw + (1 if wid < self.batches_consumed % nw else 0)
        skip = my_batches * self.batch_size
        epoch = 0
        while True:
            perm = np.random.default_rng((self.seed, epoch)).permutation(self.n_chunks)
            mine = perm[shard::n_shards]
            if skip >= len(mine):
                skip -= len(mine)
                epoch += 1
                continue
            for ci in mine[skip:]:
                start = int(ci) * self.seq_len
                chunk = torch.from_numpy(data[start:start + self.seq_len + 1].astype(np.int64))
                yield chunk[:-1], chunk[1:]
            skip = 0
            epoch += 1


def make_loader(cfg: TrainConfig, rank: int, world: int, batches_consumed: int, seed: int) -> Iterator:
    ds = MemmapTokenDataset(os.path.join(cfg.data_dir, "train.bin"), cfg.seq_len, cfg.batch_size, seed,
                            rank, world, batches_consumed)
    dl = DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
                    persistent_workers=cfg.num_workers > 0, prefetch_factor=4 if cfg.num_workers > 0 else None)
    return iter(dl)


@torch.no_grad()
def evaluate(model, cfg: TrainConfig, device, autocast_ctx, rank: int, world: int) -> Optional[float]:
    path = os.path.join(cfg.data_dir, "val.bin")
    if not os.path.exists(path) or os.path.getsize(path) < 2 * (cfg.seq_len + 1):
        return None
    data = np.memmap(path, dtype=np.uint16, mode="r")
    n_chunks = (len(data) - 1) // cfg.seq_len
    rng = np.random.default_rng(12345)
    idx = rng.choice(n_chunks, size=min(n_chunks, cfg.eval_batches * cfg.batch_size * world), replace=False)
    idx = idx[rank::world]
    model.eval()
    losses = []
    for b in range(0, len(idx), cfg.batch_size):
        rows = [data[int(c) * cfg.seq_len: int(c) * cfg.seq_len + cfg.seq_len + 1].astype(np.int64) for c in idx[b:b + cfg.batch_size]]
        t = torch.from_numpy(np.stack(rows)).to(device, non_blocking=True)
        with autocast_ctx:
            _, loss = model(t[:, :-1], targets=t[:, 1:])
        losses.append(loss.float())
    model.train()
    mean = torch.stack(losses).mean() if losses else torch.tensor(float("nan"), device=device)
    if world > 1:
        dist.all_reduce(mean, op=dist.ReduceOp.AVG)
    return mean.item()


def cosine_with_warmup(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    if step >= total:
        return min_ratio
    progress = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def unwrap(model) -> Transformer:
    model = model.module if isinstance(model, DDP) else model
    return getattr(model, "_orig_mod", model)


def save_checkpoint(path: Path, model, optimizer, scheduler, scaler, state: dict, cfg: TrainConfig) -> None:
    raw = unwrap(model)
    ckpt = {
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "model_config": raw.cfg.to_dict(),
        "train_config": dataclasses.asdict(cfg),
        **state,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def list_checkpoints(out_dir: Path) -> list[Path]:
    return sorted(out_dir.glob("ckpt_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))


def rotate_checkpoints(out_dir: Path, keep: int) -> None:
    for old in list_checkpoints(out_dir)[:-keep]:
        old.unlink(missing_ok=True)


def load_checkpoint(path: Path, model, optimizer, scheduler, scaler) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    unwrap(model).load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    return {k: ckpt[k] for k in ("step", "batches_consumed", "best_val", "tokens_seen", "rollbacks", "lr_scale") if k in ckpt}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = parse_config()

    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        backend = "nccl" if torch.cuda.is_available() and sys.platform != "win32" else "gloo"
        dist.init_process_group(backend=backend)
        rank, world, local_rank = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local_rank = 0, 1, 0
    master = rank == 0
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    device_type = device.type
    torch.manual_seed(cfg.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dtype = cfg.dtype
    if dtype == "auto":
        dtype = "bfloat16" if device_type == "cuda" and torch.cuda.is_bf16_supported() else (
            "float16" if device_type == "cuda" else "float32")
    ptdtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    autocast_ctx = torch.autocast(device_type=device_type, dtype=ptdtype) if dtype != "float32" else nullcontext()
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == "float16"))

    out_dir = Path(cfg.out_dir)
    log_file = None
    if master:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
        log_file = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")

    def log(msg: str) -> None:
        if master:
            print(msg, flush=True)

    meta_path = Path(cfg.data_dir) / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["vocab_size"] > cfg.vocab_size:
            raise SystemExit(f"tokenizer vocab {meta['vocab_size']} > model vocab_size {cfg.vocab_size}")
    model = Transformer(cfg.model_config()).to(device)
    model.gradient_checkpointing = cfg.grad_checkpointing
    n_params = model.num_parameters()
    optimizer = model.configure_optimizer(cfg.lr, cfg.weight_decay, cfg.betas, device_type)
    lr_scale = 1.0

    def lr_lambda(step: int) -> float:
        return lr_scale * cosine_with_warmup(step, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio)

    def refresh_lr() -> None:
        for g in optimizer.param_groups:
            g["lr"] = cfg.lr * lr_lambda(state["step"])

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    state = {"step": 0, "batches_consumed": 0, "best_val": float("inf"), "tokens_seen": 0, "rollbacks": 0, "lr_scale": 1.0}
    resume_path: Optional[Path] = None
    if cfg.resume == "auto":
        ckpts = list_checkpoints(out_dir)
        resume_path = ckpts[-1] if ckpts else None
    elif cfg.resume != "none":
        resume_path = Path(cfg.resume)
    if resume_path is not None:
        state.update(load_checkpoint(resume_path, model, optimizer, scheduler, scaler))
        lr_scale = state["lr_scale"]
        refresh_lr()
        log(f"resumed from {resume_path} at step {state['step']}")

    train_model = torch.compile(model) if cfg.compile else model
    if ddp:
        train_model = DDP(train_model, device_ids=[local_rank] if device_type == "cuda" else None)

    tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * cfg.seq_len * world
    flops_per_step = model.flops_per_token(cfg.seq_len) * tokens_per_step
    log(f"model: {n_params / 1e6:.1f}M params ({model.num_parameters(True) / 1e6:.1f}M non-embedding) | "
        f"dtype={dtype} | device={device} x{world} | tokens/step={tokens_per_step:,} | "
        f"total tokens={tokens_per_step * cfg.max_steps / 1e9:.2f}B")

    data_seed = cfg.seed + 7919 * state["rollbacks"]
    train_iter = make_loader(cfg, rank, world, state["batches_consumed"], data_seed)

    last_saved_step = -1

    def checkpoint_now(tag: Optional[str] = None) -> None:
        nonlocal last_saved_step
        if not master:
            return
        if tag is None:
            if state["step"] == last_saved_step:
                return
            last_saved_step = state["step"]
        path = out_dir / (f"{tag}.pt" if tag else f"ckpt_{state['step']:07d}.pt")
        save_checkpoint(path, model, optimizer, scheduler, scaler, {**state, "lr_scale": lr_scale}, cfg)
        if tag is None:
            rotate_checkpoints(out_dir, cfg.keep_last)
        log(f"saved checkpoint {path}")

    stopped_early = False
    stop_file = out_dir / "STOP"
    stop_file.unlink(missing_ok=True)
    model.train()
    bad_streak = 0
    t_last = time.time()
    tokens_since_log = 0
    if device_type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        while state["step"] < cfg.max_steps:
            loss_accum = torch.zeros((), device=device)
            for micro in range(cfg.grad_accum_steps):
                x, y = next(train_iter)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                sync = train_model.no_sync() if ddp and micro < cfg.grad_accum_steps - 1 else nullcontext()
                with sync:
                    with autocast_ctx:
                        _, loss = train_model(x, targets=y)
                        loss = loss / cfg.grad_accum_steps
                    scaler.scale(loss).backward()
                loss_accum += loss.detach()
            state["batches_consumed"] += cfg.grad_accum_steps

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            finite = bool(torch.isfinite(grad_norm))

            if finite:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                state["step"] += 1
                state["tokens_seen"] += tokens_per_step
                bad_streak = 0
            else:
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                bad_streak += 1
                log(f"step {state['step']}: non-finite loss/grad (streak {bad_streak}), update skipped")
            optimizer.zero_grad(set_to_none=True)
            tokens_since_log += tokens_per_step

            if bad_streak >= cfg.max_bad_steps:
                ckpts = list_checkpoints(out_dir)
                if not ckpts or state["rollbacks"] >= cfg.max_rollbacks:
                    raise RuntimeError("training diverged (persistent NaN/Inf) and no rollback is possible; "
                                       "lower lr, raise warmup_steps, or check the data")
                state["rollbacks"] += 1
                rb = state["rollbacks"]
                restored = load_checkpoint(ckpts[-1], model, optimizer, scheduler, scaler)
                state.update({**restored, "rollbacks": rb})
                lr_scale = lr_scale * cfg.rollback_lr_factor
                refresh_lr()
                train_iter = make_loader(cfg, rank, world, state["batches_consumed"], cfg.seed + 7919 * rb)
                bad_streak = 0
                log(f"ROLLBACK #{rb} to {ckpts[-1].name}: lr scaled by {lr_scale:.3f}, new data order")
                continue

            step = state["step"]
            if finite and step % cfg.log_interval == 0:
                if ddp:
                    dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
                loss_val = loss_accum.item()
                dt = time.time() - t_last
                tok_s = tokens_since_log / dt
                rec = {
                    "step": step, "loss": round(loss_val, 4), "ppl": round(math.exp(min(loss_val, 20)), 2),
                    "lr": optimizer.param_groups[0]["lr"], "grad_norm": round(grad_norm.item(), 3),
                    "tok_per_s": round(tok_s), "tokens_seen": state["tokens_seen"], "time": round(time.time()),
                }
                if device_type == "cuda":
                    rec["vram_alloc_gb"] = round(torch.cuda.memory_allocated(device) / 2**30, 2)
                    rec["vram_peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
                    rec["vram_reserved_gb"] = round(torch.cuda.memory_reserved(device) / 2**30, 2)
                    rec["tflops"] = round(flops_per_step * (tokens_since_log / tokens_per_step) / dt / 1e12, 1)
                if dtype == "float16":
                    rec["loss_scale"] = scaler.get_scale()
                if master:
                    vram = f" | vram {rec['vram_alloc_gb']:.2f}/{rec['vram_peak_gb']:.2f}G" if "vram_alloc_gb" in rec else ""
                    print(f"step {step:>7} | loss {rec['loss']:.4f} | ppl {rec['ppl']:>9.2f} | lr {rec['lr']:.2e} | "
                          f"gnorm {rec['grad_norm']:.2f} | {tok_s:,.0f} tok/s{vram}", flush=True)
                    log_file.write(json.dumps(rec) + "\n")
                    log_file.flush()
                t_last, tokens_since_log = time.time(), 0

            if finite and step % cfg.eval_interval == 0:
                val = evaluate(model, cfg, device, autocast_ctx, rank, world)
                if val is not None:
                    log(f"step {step:>7} | VAL loss {val:.4f} | ppl {math.exp(min(val, 20)):.2f}")
                    if master:
                        log_file.write(json.dumps({"step": step, "val_loss": val, "val_ppl": math.exp(min(val, 20))}) + "\n")
                    if val < state["best_val"]:
                        state["best_val"] = val
                        checkpoint_now("best")
                t_last = time.time()

            if finite and step % cfg.ckpt_interval == 0:
                checkpoint_now()

            if stop_file.exists():
                log(f"stop file found at step {step} — saving checkpoint and exiting")
                checkpoint_now()
                stop_file.unlink(missing_ok=True)
                stopped_early = True
                break

        if stopped_early:
            log(f"stopped at step {state['step']} of {cfg.max_steps}; rerun the same command to continue")
        else:
            checkpoint_now()
            checkpoint_now("final")
            log("training complete")
    except KeyboardInterrupt:
        log("interrupted — saving checkpoint")
        checkpoint_now()
    except BaseException as e:
        import traceback
        crash = out_dir / "crash.log"
        with open(crash, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} step {state['step']} "
                     f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        log(f"CRASH at step {state['step']}: {type(e).__name__}: {e} (traceback in {crash})")
        raise
    finally:
        if log_file:
            log_file.close()
        if ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
