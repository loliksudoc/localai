# my_custom_llm: a Russian life-assistant LLM built from scratch

This is an end-to-end pipeline for a Mini-LLaMA decoder-only transformer (~110M parameters with the default spec). Every stage is written from scratch and nothing is downloaded from a pre-trained checkpoint. The stages are the scrapers, cleaning, deduplication, a BPE tokenizer, the model, training and chat inference.

```
my_custom_llm/
├── scrapers/
│   ├── base_scraper.py       async httpx core: semaphore, per-host rate limit, UA rotation,
│   │                         retry+backoff (429/5xx, Retry-After), robots.txt, Playwright, resumable downloads
│   ├── forum_scraper.py      Pikabu, Reddit, Q&A pages (Mail.ru Answers, Habr Q&A / ex-Toster)
│   ├── subtitles_scraper.py  OpenSubtitles via the OPUS corpus, or your own .srt files
│   ├── wiki_scraper.py       ruwiki from the official dump: full articles or lead sections (API for tests)
│   └── article_scraper.py    sitemap-driven household / cooking / psychology articles
├── data/
│   ├── clean_corpus.py       cleaning + quality filters + ChatML rendering of Q&A pairs
│   ├── deduplicate.py        exact + MinHash-LSH dedup, Wikipedia mixing -> train_corpus.txt
│   └── prepare_tokens.py     corpus -> uint16 train.bin / val.bin for memory-mapped training
├── tokenizer/
│   ├── train_tokenizer.py    32k byte-level BPE -> tokenizer.json + vocab.txt
│   └── custom_tokenizer.py   CustomTokenizer: encode / decode / apply_chat_template
├── model/
│   ├── norm.py               RMSNorm
│   ├── rope.py               rotary position embeddings
│   ├── attention.py          causal MHA (SDPA/Flash) + KV cache
│   └── transformer.py        SwiGLU, blocks, tied LM head, optimizer groups
├── web/
│   ├── server.py             stdlib HTTP server + SSE token streaming
│   └── static/index.html     chat UI (no build step, no frameworks)
├── demo/                     small test checkpoint so the web chat runs out of the box
├── configs/                  base_150m.json, rtx3050_6gb.json
├── train.py                  pre-training
├── sft.py                    supervised fine-tuning on dialogues
├── generate.py
└── requirements.txt
```

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # tested: torch 2.11 + CUDA 12.8
pip install -r requirements.txt
```

Run every command from inside `my_custom_llm/`.

## Pipeline

```bash
# 1. Collect raw data  ->  data/raw/*.jsonl  ({"source", "text"[, "turns"]})
python -m scrapers.subtitles_scraper opus                  # 2.67M dialogue scenes, 2.4 GB
python -m scrapers.forum_scraper pikabu --pages 200
python -m scrapers.forum_scraper qa --site qna_habr --start-id 1 --end-id 1412000 --sample 100000
python -m scrapers.wiki_scraper dump --download --full-text   # whole articles (chosen 2026-09-22); omit --full-text for leads only
python -m scrapers.forum_scraper qa --site otvet_mailru --start-id 250000000 --end-id 270400000 --sample 100000
python -m scrapers.article_scraper --domains https://YOUR-LICENSED-SITE.ru --include "/articles/"

# 2. Clean  ->  data/clean/
python -m data.clean_corpus

# 3. Dedup + mix  ->  data/train_corpus.txt
#    --wiki-ratio 1.0 keeps all of Wikipedia (~45-50 % of the corpus with --full-text);
#    the original spec's 10-15 % cap (--wiki-ratio 0.12) would discard most of it
python -m data.deduplicate --wiki-ratio 1.0

# 4. Tokenizer  ->  tokenizer/tokenizer.json, tokenizer/vocab.txt
python -m tokenizer.train_tokenizer --sample-gb 1.5

# 5. Tokenize  ->  data/tokens/{train,val}.bin
python -m data.prepare_tokens

# 6. Train (resumes automatically from the latest checkpoint in out_dir)
python train.py --config configs/rtx3050_6gb.json
torchrun --nproc_per_node=4 train.py --config configs/base_150m.json   # multi-GPU (Linux)

# 7. Chat
python generate.py --ckpt checkpoints/rtx3050/best.pt
```

## SFT: turning the base model into a chat model

Pre-training produces a model that continues text. Answering questions is taught in a
second, much cheaper stage on ChatML dialogues:

```bash
python -m data.prepare_sft                      # scraped Q&A pairs -> data/sft/{train,val}.jsonl
python sft.py --base checkpoints/rtx3050/best.pt
python generate.py --ckpt checkpoints/sft/best.pt
```

`sft.py` differs from `train.py` in three ways:

* **Loss only on the assistant's tokens.** The system prompt, the user's question and the ChatML
  headers are masked with `-100`; the closing `<|im_end|>` is trained on, which teaches the
  model to stop.
* **Small learning rate** (5e-5, roughly 1/6 of pre-training) over two epochs. A third epoch
  overfits: validation perplexity rose from 26.9 to 28.2 and did not recover.
* **Per-batch padding** on the right. With causal attention real tokens never attend to
  padding, and padded positions are never loss targets.

Dialogues that do not fit into `--max-len` are skipped rather than truncated. Truncation can
cut the answer away entirely, leaving an example with nothing to learn from and a NaN loss,
since the loss would average over zero targets.

The SFT checkpoint has the same format as a pre-training one, so `generate.py`, `web/server.py`
and the app in `site/` take it directly.

`data/prepare_sft.py` takes `--cap PREFIX=N` to limit any one source, `--repeat PREFIX=N` to
weight a small group up after deduplication, and `--exempt PREFIX` to lift the length floors
for hand-written short exchanges.

## Web chat

```bash
python -m web.server                                      # demo checkpoint on 127.0.0.1:8000
python -m web.server --ckpt checkpoints/best.pt --tokenizer tokenizer/tokenizer.json
```

`web/server.py` is a stdlib `ThreadingHTTPServer` (no Flask/FastAPI): it serves the chat page,
exposes `GET /api/info` with the model card and streams tokens over Server-Sent Events from
`POST /api/chat`, reusing `generate.py` for sampling and the KV cache. The UI (`web/static/index.html`,
plain HTML/CSS/JS) has live token streaming, sliders for temperature / top-k / top-p / repetition
penalty, a chat and a raw-completion mode, an editable system prompt and tokens-per-second readout.

Generation is serialised with a lock, so one model instance serves one request at a time. The server
binds to localhost and has **no authentication**. Do not expose it to a network.

`demo/` holds the small test checkpoint (0.6M parameters, trained on synthetic data) so the page
runs before the real model exists. Point `--ckpt` at your own checkpoint once training is done.

## Runs

| run | parameters | steps | validation perplexity |
|---|---|---|---|
| 1 | 109.5M | 17,000 | 14.43 |
| 2 | 149.8M, `configs/rtx3050_150m.json` | 17,000 | 13.56 |

Run 1 used a corpus that was half subtitles, and it learned to answer in short disconnected
lines. Run 2 moved most of that share to Wikipedia, documentation and articles.

## Model size

| config | params (tied embeddings) |
|---|---|
| spec: d=768, L=12, H=12, SwiGLU hidden 2048 | **109.5M** (85.0M non-embedding) |
| same, `--tie_embeddings false` | 134.1M |
| `--n_layers 16` | 137.8M |
| `--n_layers 18` | 152.0M |

The width-first option in the table is the one that was trained: d_model 896 over 12 layers
measured 4.05 GB peak VRAM against about 6 GB for the 18-layer variant.

## Live scraper test results (2026-09-19)

| source | status |
|---|---|
| Pikabu | works: 12 stories from 18 requests, no errors. Only the first comments are in static HTML (the rest load via AJAX). |
| Habr Q&A | works. Many ids are 404 (deleted questions); that is normal. |
| Mail.ru Answers | works via JSON-LD. Some answers are AI-generated; consider filtering them. |
| Wikipedia API / dump | works. Needs `WIKIMEDIA_UA` in `wiki_scraper.py` with **your** contact e-mail. |
| OPUS subtitles | works: 0.66 GB gzipped -> 2.67M scenes, 2.4 GB of text (measured 2026-09-22). |
| Reddit | **blocked**: robots.txt is `Disallow: /` and the Public Content Policy restricts reuse. Only usable under an agreement with Reddit. |
| article_scraper | works on sites with plain XML sitemaps (tested: habr.com). Wikimedia sites return 403 (use the API or dumps instead); wikiHow serves a bot challenge (not bypassed). Install `trafilatura`. |

On Windows, run commands from PowerShell or cmd. Git Bash rewrites arguments that start with `/`, for example `--include "/articles/"`.

## Things to know

- **Selectors drift.** Websites change their HTML. Test each scraper with a small run (`--pages 2 -v`) and check the CSS selectors near the top of `forum_scraper.py` before a long crawl.
- **Legal.** robots.txt is respected by default. OpenSubtitles text comes from the OPUS research release because the site itself forbids scraping. Reddit's API terms require OAuth registration for more than light use. Check each site's ToS and licence, especially for `article_scraper.py`, where you choose the domains.
- **Volume.** The two bulk sources together are below 5 GB: OPUS subtitles give 2.4 GB (1.28B characters, measured) and the Wikipedia leads roughly 1 GB. Forum scraping at polite rates adds hundreds of MB per day. Reaching 5–15 GB needs weeks of Q&A crawling or more licensed bulk corpora.
- **Base model ≠ assistant.** Pre-training gives a model that continues text. Q&A pairs are rendered as ChatML (`--chatml-ratio`), so the model learns the format, but a reliable assistant needs an SFT pass on ChatML dialogues.
- **Resuming.** Resuming continues the data stream from exactly the next batch, as long as `num_workers` is the same as in the original run. If you change `max_steps`, the cosine LR schedule is stretched to the new length.
- **datasketch ≥ 2.0** requires a hashing `scheme` argument; `deduplicate.py` works with both old and new versions.
- **RTX 3050 (6 GB), measured 2026-09-22.** `configs/rtx3050_6gb.json`: seq 2048, micro-batch 1, no activation checkpointing, bf16, 64 accumulation steps = 131k tokens per optimizer step. Real `train.py` throughput: **~7,100 tokens/s**, peak VRAM 3.8 GB. 17,000 steps = 2.2B tokens (Chinchilla-optimal for 110M) = **~3.6 days non-stop**. Bigger micro-batches do not help: above ~4.6 GB the Windows driver silently spills VRAM into system RAM and throughput collapses (1,440 tok/s at 10 GB 'reserved'). Close games / GPU-heavy apps while training; stop with Ctrl+C and rerun the same command to resume.
