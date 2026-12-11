# Ailan

A Russian-language assistant trained from scratch on a single RTX 3050. No pre-trained
language model weights are downloaded or fine-tuned: the tokenizer, the transformer, the
training loop and the corpus tools are all in this repository, and so is the web app that
serves the result.

Speech recognition is the one exception. Voice messages go through `faster-whisper`,
which is a pre-trained model, and it runs locally.

## Results

| | |
|---|---|
| Parameters | 149.8M (d_model 896, 12 layers, 14 heads, seq 2048) |
| Pre-training | 17,000 steps, 2.2B tokens, validation perplexity 13.56 |
| Hardware | RTX 3050 6 GB, about five days |
| Fine-tuning | 21,315 dialogues, validation perplexity 10.04 |
| Corpus | Russian Wikipedia, subtitles, documentation, how-to articles, recipes, forum Q&A |

A model this size writes fluent Russian but holds very few facts. It answers "как убрать
накипь в чайнике" with confident nonsense. Two things make it usable anyway.

**It admits what it does not know.** The fine-tuning set includes refusals, so questions
about dates, capitals and arithmetic get "не знаю, проверьте в поиске" rather than an
invention.

**It looks the answer up.** 12,769 question-and-answer pairs from the collected articles
are indexed with BM25. When a question matches one, the site serves that text and links
the source instead of generating. Measured on a calibration set: 11 of 14 relevant
questions matched, 0 of 12 unrelated ones.

## Layout

```
my_custom_llm/      the model and everything that feeds it
  scrapers/         sitemap crawling, rate limiting, robots.txt, resumable runs
  data/             cleaning, deduplication, tokenization, SFT set construction
  tokenizer/        32k byte-level BPE trained on the corpus
  model/            RMSNorm, RoPE, SwiGLU, KV cache, tied LM head
  train.py          pre-training
  sft.py            supervised fine-tuning
  tools/            evaluation and checkpoint comparison
site/               FastAPI app: chat, accounts, memory, retrieval, voice input
```

## Running the site

```bash
cd site
cp .env.example .env          # fill in SECRET_KEY, point MODEL_CHECKPOINT at a checkpoint
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8080
```

The chat works without an account. Signing in adds conversation memory and a short
profile the model sees in its system prompt. Registration is invite-gated.

Voice input needs `faster-whisper`; the model downloads on first use into `site/var/`.
Set `VOICE_ENABLED=false` to turn the feature off, and the microphone button disappears.

Retrieval reads `my_custom_llm/data/raw/dialogues_life.jsonl`, which this repository does
not ship. Without it the site still runs and every answer comes from the model.

## Training from scratch

See [my_custom_llm/README.md](my_custom_llm/README.md) for the full pipeline, measured
throughput and the hardware notes.

## Data

The corpus is not in this repository. The scrapers respect robots.txt and refuse to work
around bot protection, but the sites you point them at have their own terms, and checking
them is on you.

## Licence

MIT, see [LICENSE](LICENSE). That covers the code in this repository.

The two typefaces in `site/app/static/fonts/` are not mine to relicense. Golos Text and
Unbounded are both released under the SIL Open Font License, which travels with the files.
Neither the corpus nor any trained checkpoint is in this repository, so neither is covered
either way.
