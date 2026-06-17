# News summarization → `news_features`

Code: [`news_summary.py`](news_summary.py) · Config: `configs/default.yaml → llm`, `news_summary`

`news_summary.py` turns each **day's** raw news into one compact `news_features` record the
trading agent can read, using an LLM (a local vLLM server by default, or OpenAI for no-GPU
users). The summary is an **objective per-day feature**: it says what happened and **why it
could push the price up or down** (the news part of a buy/sell rationale) — it does *not* decide
the action, which the agent judges from news + trend + position together.

Two **separate** summaries are produced, mirroring the shared/per-ticker split in data collection:

| Summary | Scope | Source | Output | Runs |
|---|---|---|---|---|
| **Macro** | shared | `news/raw/macro_news.jsonl` | `news/news_features_macro.json` | **once for the whole universe** |
| **Company** | per ticker | `news/raw/{company,finnhub,alphavantage}_<T>.jsonl` | `news/news_features_<T>.json` | per ticker |

Macro news is the **same file for every ticker**, so it is summarized **once**, not once per
ticker. Input assembly later combines the company summary (ticker-specific) with the shared
macro summary for each day. Design:

- **Every day that has news is summarized** (no signals/decision points needed). Days without
  news get the no-news default with **no LLM call**. The default range is the project window
  (`project.start..end`); pass `--dates-from <csv>` to restrict to specific dates.
- **Body-based summaries, not headlines.** Input is the extractive summaries already in
  `news/raw/*.jsonl` (FNSPID Textrank/LSA, Finnhub/AV summary fields), so the model judges by
  content and ignores clickbait titles.
- **One call per day, not per article.** The day's articles (plus a short prior window) are
  capped, so the work scales with days, not the volume of news.
- **Cached by date + concurrent.** Re-runs skip cached dates; requests run with `workers`
  concurrency so the vLLM server batches them.

Each record (company and macro share the same schema):

```json
{"daily_news_summary": "...(English; what happened + why it's bullish/bearish)...",
 "sentiment": "positive|neutral|negative|mixed",
 "event_type": "earnings|macro|product|...|none", "expected_impact": "upward|neutral|downward|mixed",
 "importance": "low|medium|high"}
```

> These summaries are reused twice: as a **feature** for the trading agent, and as the **training
> labels** for the 0.6B news-summarizer student (see [train/README.md](../train/README.md)).

## Backend (`configs/default.yaml` → `llm`)

| Backend | When | Cost |
|---|---|---|
| `vllm` (default) | local OpenAI-compatible server (e.g. served Qwen3-Next) | none per call |
| `openai` | no GPU; needs `OPENAI_API_KEY` | ~`$0.08` (NVDA) / ~`$37` (S&P 500) with `gpt-4o-mini` |

Set `backend`, `vllm_model` / `openai_model`, and `vllm_base_url` under `llm`; tune
`max_articles_per_day`, `window_days`, and `workers` under `news_summary`.

## Run

```bash
# local vLLM (default): no key needed. For backend: openai, export OPENAI_API_KEY first.
python -m mla.labeling.news_summary                  # macro (once) + all config tickers
python -m mla.labeling.news_summary --tickers NVDA   # macro (once) + NVDA
python -m mla.labeling.news_summary --skip-macro     # company only (macro already done)
python -m mla.labeling.news_summary --skip-company   # shared macro only
```

Outputs: `<data_dir>/news/news_features_macro.json` and `news_features_<TICKER>.json`
(`date -> news_features`).
