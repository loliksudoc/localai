"""Train a 32,000-token byte-level BPE tokenizer from scratch on ``train_corpus.txt``."""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizer.custom_tokenizer import SPECIAL_TOKENS, CustomTokenizer

DOC_SEPARATOR = "<|endoftext|>"
_SPECIAL_RE = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))


def iter_documents(corpus: Path) -> Iterator[str]:
    buf: list[str] = []
    with open(corpus, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.rstrip("\n") == DOC_SEPARATOR:
                if buf:
                    yield "".join(buf).rstrip("\n")
                buf = []
            else:
                buf.append(line)
    if buf:
        yield "".join(buf).rstrip("\n")


def sampled_documents(corpus: Path, sample_bytes: float, seed: int) -> Iterator[str]:
    total = corpus.stat().st_size
    keep_p = min(1.0, sample_bytes / max(1, total))
    rng = random.Random(seed)
    taken = 0
    for doc in iter_documents(corpus):
        if rng.random() > keep_p:
            continue
        doc = _SPECIAL_RE.sub("\n", doc)
        taken += len(doc.encode("utf-8"))
        yield doc
        if taken >= sample_bytes:
            break
    print(f"\ntokenizer trained on {taken / 1e9:.2f} GB of text")


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def write_vocab_txt(tok: Tokenizer, path: Path) -> None:
    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}
    vocab = sorted(tok.get_vocab(with_added_tokens=True).items(), key=lambda kv: kv[1])
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for token, idx in vocab:
            if token in SPECIAL_TOKENS:
                readable = token
            else:
                raw = bytes(byte_decoder.get(ch, 63) for ch in token)
                readable = raw.decode("utf-8", errors="backslashreplace")
            readable = "".join(
                ch if ch == " " or unicodedata.category(ch)[0] not in "CZ" else ch.encode("unicode_escape").decode("ascii")
                for ch in readable)
            fh.write(f"{idx}\t{token}\t{readable}\n")


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def sanity_check(tok_path: Path) -> None:
    t = CustomTokenizer(tok_path)
    samples = [
        "Привет! Как дела? Сегодня отличная погода для прогулки в парке.",
        "Чтобы убрать накипь с чайника, вскипятите воду с лимонной кислотой (2 ст. л.).",
        "Machine learning и нейросети — это просто, если разобраться. Цена: 1499 руб.",
    ]
    print("\n=== sanity check ===")
    for s in samples:
        ids = t.encode(s)
        back = t.decode(ids)
        assert back == s, f"round-trip failed:\n{s!r}\n{back!r}"
        print(f"{len(s):>4} chars -> {len(ids):>3} tokens ({len(s) / len(ids):.2f} chars/token)  OK")
    chat = t.apply_chat_template([{"role": "user", "content": "Как сварить гречку?"}])
    assert chat[0] == t.im_start_id and t.im_end_id in chat
    print("chat template:", repr(t.decode(chat, skip_special_tokens=False)))
    print(f"vocab size: {t.vocab_size}, special ids: eot={t.eot_id} pad={t.pad_id} "
          f"im_start={t.im_start_id} im_end={t.im_end_id}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default="data/train_corpus.txt")
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    p.add_argument("--vocab-size", type=int, default=32000)
    p.add_argument("--sample-gb", type=float, default=1.5)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    corpus = Path(args.corpus)
    if not corpus.exists():
        sys.exit(f"corpus not found: {corpus}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        max_token_length=32,
        show_progress=True,
    )
    tok.train_from_iterator(sampled_documents(corpus, args.sample_gb * 1e9, args.seed), trainer=trainer)

    for i, t in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(t) == i, f"special token {t} has id {tok.token_to_id(t)}, expected {i}"
    size = tok.get_vocab_size(with_added_tokens=True)
    if size != args.vocab_size:
        print(f"WARNING: vocab has {size} tokens, not {args.vocab_size} — the corpus sample is too small "
              f"to learn enough merges. Train on more text (or lower --min-frequency).")

    tok_path = out_dir / "tokenizer.json"
    tok.save(str(tok_path))
    write_vocab_txt(tok, out_dir / "vocab.txt")
    print(f"saved {tok_path} and {out_dir / 'vocab.txt'}")
    sanity_check(tok_path)


if __name__ == "__main__":
    main()
