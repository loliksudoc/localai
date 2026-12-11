"""Stage 3: deduplicate cleaned JSONL and build the final ``train_corpus.txt``."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import re
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

EOT_SEPARATOR = "\n<|endoftext|>\n"
_NORM_RE = re.compile(r"[^\w]+", re.UNICODE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

_MH_PERMS = None
_MH_NUM_PERM = 128
_MH_SHINGLE = 5
_MH_KW: dict = {}


def scheme_kwargs(num_perm: int, seed: int) -> dict:
    from datasketch import MinHash
    scheme = getattr(MinHash(num_perm=num_perm, seed=seed), "scheme", None)
    return {"scheme": scheme} if scheme is not None else {}


def exact_key(text: str) -> bytes:
    norm = _NORM_RE.sub(" ", text.lower()).strip()
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()


def shingles(text: str, k: int) -> set[bytes]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        s = " ".join(words)
        return {s[i:i + 5].encode("utf-8") for i in range(max(1, len(s) - 4))}
    return {" ".join(words[i:i + k]).encode("utf-8") for i in range(len(words) - k + 1)}


def _init_worker(num_perm: int, shingle: int, seed: int) -> None:
    global _MH_PERMS, _MH_NUM_PERM, _MH_SHINGLE, _MH_KW
    from datasketch import MinHash
    _MH_NUM_PERM, _MH_SHINGLE = num_perm, shingle
    _MH_KW = scheme_kwargs(num_perm, seed)
    _MH_PERMS = MinHash(num_perm=num_perm, seed=seed).permutations


def _signature(item: tuple[int, str]) -> tuple[int, np.ndarray]:
    from datasketch import MinHash
    idx, text = item
    m = MinHash(num_perm=_MH_NUM_PERM, permutations=_MH_PERMS, **_MH_KW)
    m.update_batch(list(shingles(text, _MH_SHINGLE)))
    return idx, m.hashvalues


def iter_records(in_dir: Path) -> Iterator[dict]:
    for f in sorted(in_dir.glob("*.jsonl")):
        with open(f, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue


def is_wiki(source: str) -> bool:
    return source.startswith("wiki")


def group_of(source: str) -> str:
    return (source or "unknown").split(":")[0].strip() or "unknown"


def parse_mix(spec: str) -> dict[str, float]:
    mix = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        name, _, weight = part.partition("=")
        mix[name.strip()] = float(weight)
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("mix weights must be positive")
    return {k: v / total for k, v in mix.items()}


def dedup(in_dir: Path, work_dir: Path, use_minhash: bool, num_perm: int, threshold: float,
          workers: int, seed: int, minhash_skip: tuple[str, ...] = ()) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    seen_exact: set[bytes] = set()
    stats = {"in": 0, "exact_dup": 0, "near_dup": 0, "kept": 0}

    lsh = None
    if use_minhash:
        from datasketch import LeanMinHash, MinHashLSH
        lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        mh_kw = scheme_kwargs(num_perm, seed)

    def exact_filtered() -> Iterator[tuple[int, dict]]:
        for i, rec in enumerate(iter_records(in_dir)):
            stats["in"] += 1
            k = exact_key(rec["text"])
            if k in seen_exact:
                stats["exact_dup"] += 1
                continue
            seen_exact.add(k)
            yield i, rec

    group_files: dict[str, object] = {}

    def emit(rec: dict) -> None:
        stats["kept"] += 1
        group = group_of(rec.get("source", ""))
        if group not in group_files:
            group_files[group] = open(work_dir / f"{group}.jsonl", "w", encoding="utf-8")
        group_files[group].write(json.dumps(rec, ensure_ascii=False) + "\n")
        if stats["kept"] % 100_000 == 0:
            print(f"  ... {stats}", flush=True)

    try:

        if lsh is None:
            for _, rec in exact_filtered():
                emit(rec)
        else:
            def blocks(size: int = 20_000) -> Iterator[list[tuple[int, dict]]]:
                block: list[tuple[int, dict]] = []
                for item in exact_filtered():
                    block.append(item)
                    if len(block) >= size:
                        yield block
                        block = []
                if block:
                    yield block

            with mp.Pool(workers, initializer=_init_worker, initargs=(num_perm, 5, seed)) as pool:
                for block in blocks():
                    need = [(i, rec["text"]) for i, rec in block if not rec.get("source", "").startswith(minhash_skip)]
                    sigs = dict(pool.map(_signature, need, chunksize=256)) if need else {}
                    for idx, rec in block:
                        hv = sigs.get(idx)
                        if hv is None:
                            emit(rec)
                            continue
                        mh = LeanMinHash(seed=seed, hashvalues=hv, **mh_kw)
                        if lsh.query(mh):
                            stats["near_dup"] += 1
                            continue
                        lsh.insert(str(idx), mh, check_duplication=False)
                        emit(rec)
    finally:
        for fh in group_files.values():
            fh.close()
    print(f"dedup done: {stats}")
    for name in sorted(group_files):
        size = (work_dir / f"{name}.jsonl").stat().st_size
        print(f"  {name:<16} {size / 1e9:6.2f} GB")
    return work_dir


def build_corpus(work_dir: Path, out_path: Path, mix: dict[str, float], seed: int = 0,
                 include_all: tuple[str, ...] = ()) -> None:
    extras = {g: (work_dir / f"{g}.jsonl").stat().st_size for g in include_all
              if (work_dir / f"{g}.jsonl").exists()}
    mix = {g: w for g, w in mix.items() if g not in extras}
    available = {g: (work_dir / f"{g}.jsonl").stat().st_size for g in mix
                 if (work_dir / f"{g}.jsonl").exists()}
    missing = [g for g in mix if g not in available]
    if missing:
        print(f"  note: no data for {missing} — their share is dropped from the mix")
    if not available:
        raise SystemExit(f"no group files in {work_dir}; expected {sorted(mix)}")

    weights = {g: mix[g] for g in available}
    total_w = sum(weights.values())
    weights = {g: w / total_w for g, w in weights.items()}
    scale = min(available[g] / w for g, w in weights.items() if w > 0)
    targets = {g: w * scale for g, w in weights.items()}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}
    n_docs = 0
    rng = random.Random(seed)
    for group in extras:
        targets[group] = float("inf")
        available[group] = extras[group]

    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        first = True
        for group, target in sorted(targets.items(), key=lambda kv: -kv[1]):
            keep_p = min(1.0, 1.05 * target / max(1, available[group]))
            got = 0
            with open(work_dir / f"{group}.jsonl", "r", encoding="utf-8") as fh:
                for line in fh:
                    if got >= target:
                        break
                    if keep_p < 1.0 and rng.random() > keep_p:
                        continue
                    text = json.loads(line)["text"]
                    if not first:
                        out.write(EOT_SEPARATOR)
                    first = False
                    out.write(text)
                    got += len(text.encode("utf-8"))
                    n_docs += 1
            written[group] = got

    total = sum(written.values())
    print(f"\n=== {out_path}: {n_docs:,} docs, {total / 1e9:.2f} GB ===")
    for g, b in sorted(written.items(), key=lambda kv: -kv[1]):
        if g in extras:
            print(f"  {g:<16} {b / 1e9:6.2f} GB   {b / max(1, total):5.1%}   (added in full)")
        else:
            print(f"  {g:<16} {b / 1e9:6.2f} GB   {b / max(1, total):5.1%}   (target {weights[g]:.0%}, "
                  f"available {available[g] / 1e9:.2f} GB)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", default="data/clean")
    p.add_argument("--work-dir", default="data/dedup")
    p.add_argument("--out", default="data/train_corpus.txt")
    p.add_argument("--no-minhash", action="store_true", help="exact dedup only")
    p.add_argument("--num-perm", type=int, default=64, help="64 keeps the LSH index within ~16 GB machines")
    p.add_argument("--minhash-skip", default="wiki", help="comma-separated source prefixes that get exact dedup only (wiki pages are unique by construction)")
    p.add_argument("--threshold", type=float, default=0.8, help="Jaccard similarity for near-duplicates")
    p.add_argument("--mix", default="wikipedia=0.55,subtitles=0.15,docs=0.13,articles=0.12,qna_habr=0.03,otvet_mailru=0.02",
                   help="corpus proportions by source group, e.g. 'wikipedia=0.5,subtitles=0.2'")
    p.add_argument("--add-all", default="docs,articles,qna_habr,otvet_mailru,pikabu",
                   help="source groups written in full instead of being a share of --mix")
    p.add_argument("--skip-dedup", action="store_true",
                   help="reuse the group files in --work-dir and only rebuild the corpus")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    work_dir = Path(args.work_dir)
    if not args.skip_dedup:
        dedup(Path(args.inp), work_dir, not args.no_minhash, args.num_perm,
              args.threshold, args.workers, args.seed,
              tuple(s for s in args.minhash_skip.split(",") if s))
    build_corpus(work_dir, Path(args.out), parse_mix(args.mix), args.seed,
                 tuple(g.strip() for g in args.add_all.split(",") if g.strip()))


if __name__ == "__main__":
    main()
