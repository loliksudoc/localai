"""Thin Python wrapper around the trained ``tokenizer.json`` (Rust-backed HF ``tokenizers``)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer

EOT = "<|endoftext|>"
PAD = "<|pad|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
SPECIAL_TOKENS = [EOT, PAD, IM_START, IM_END]

DEFAULT_PATH = Path(__file__).resolve().parent / "tokenizer.json"


def sanitize(text: str) -> str:
    for tok in SPECIAL_TOKENS:
        text = text.replace(tok, tok.replace("<|", "< |"))
    return text


class CustomTokenizer:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run tokenizer/train_tokenizer.py first")
        self._tok = Tokenizer.from_file(str(path))
        ids = {t: self._tok.token_to_id(t) for t in SPECIAL_TOKENS}
        missing = [t for t, i in ids.items() if i is None]
        if missing:
            raise ValueError(f"tokenizer is missing special tokens: {missing}")
        self.eot_id = ids[EOT]
        self.eos_id = self.eot_id
        self.pad_id = ids[PAD]
        self.im_start_id = ids[IM_START]
        self.im_end_id = ids[IM_END]
        self.special_ids = set(ids.values())

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size(with_added_tokens=True)

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_eos: bool = False, allow_special: bool = True) -> list[int]:
        if not allow_special:
            text = sanitize(text)
        text = text.encode("utf-8", errors="replace").decode("utf-8")
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(self, texts: Sequence[str], add_eos: bool = False) -> list[list[int]]:
        encs = self._tok.encode_batch(list(texts), add_special_tokens=False)
        return [e.ids + [self.eos_id] if add_eos else e.ids for e in encs]

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def id_to_token(self, idx: int) -> str | None:
        return self._tok.id_to_token(idx)

    def format_chat(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        parts = [f"{IM_START}{m['role']}\n{sanitize(m['content'])}{IM_END}" for m in messages]
        text = "\n".join(parts)
        if add_generation_prompt:
            text += ("\n" if parts else "") + f"{IM_START}assistant\n"
        return text

    def apply_chat_template(self, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
        return self.encode(self.format_chat(messages, add_generation_prompt), allow_special=True)
