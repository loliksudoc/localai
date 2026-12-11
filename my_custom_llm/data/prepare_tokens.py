"""Stage 5: tokenize ``train_corpus.txt`` into flat uint16 token files for memory-mapped training."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizer.custom_tokenizer import CustomTokenizer
from tokenizer.train_tokenizer import iter_documents


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default="data/train_corpus.txt")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--out", default="data/tokens")
    p.add_argument("--val-fraction", type=float, default=0.005)
    p.add_argument("--batch-docs", type=int, default=2000)
    args = p.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    tok = CustomTokenizer(args.tokenizer)
    assert tok.vocab_size <= 65535, "uint16 storage requires vocab_size <= 65535"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus_bytes = Path(args.corpus).stat().st_size
    val_cut = int(args.val_fraction * 2**32)

    n_tok = {"train": 0, "val": 0}
    n_doc = {"train": 0, "val": 0}
    files = {k: open(out / f"{k}.bin", "wb") for k in n_tok}
    bytes_seen, t0 = 0, time.time()

    def flush(batch: list[str]) -> None:
        for doc, ids in zip(batch, tok.encode_batch(batch, add_eos=True)):
            split = "val" if zlib.crc32(doc.encode("utf-8")) < val_cut else "train"
            files[split].write(np.asarray(ids, dtype=np.uint16).tobytes())
            n_tok[split] += len(ids)
            n_doc[split] += 1

    batch: list[str] = []
    for doc in iter_documents(Path(args.corpus)):
        if not doc.strip():
            continue
        batch.append(doc)
        bytes_seen += len(doc.encode("utf-8")) + 15
        if len(batch) >= args.batch_docs:
            flush(batch)
            batch = []
            el = time.time() - t0
            print(f"\r{bytes_seen / corpus_bytes:6.1%}  {n_tok['train'] / 1e6:,.0f}M train tokens  "
                  f"{bytes_seen / 1e6 / max(el, 1e-9):.1f} MB/s", end="", flush=True)
    if batch:
        flush(batch)
    for f in files.values():
        f.close()

    meta = {
        "vocab_size": tok.vocab_size, "dtype": "uint16", "eot_id": tok.eot_id,
        "train_tokens": n_tok["train"], "val_tokens": n_tok["val"],
        "train_docs": n_doc["train"], "val_docs": n_doc["val"],
        "utf8_bytes_per_token": round(corpus_bytes / max(1, sum(n_tok.values())), 3),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n{json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()
