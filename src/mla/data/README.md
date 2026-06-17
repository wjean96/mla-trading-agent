# Stage 1 — Data collection

Builds the input layers for the labeling pipeline, split into **shared** data (collected
once for the whole universe) and **per-ticker** data.

## Shared vs per-ticker

| Scope | What | Module | Output | Runs |
|---|---|---|---|---|
| **Shared** | market assets (gold, USD, oil, indices), treasury yields, VIX, FRED macro | `sources/market.py` | `processed/macro_daily.csv` | **once** |
| **Shared** | curated market-event calendar | `news/event_calendar.py` | `news/event_context_daily.csv` | once |
| **Shared** | macro news (keyword match) | `news/fnspid.py` | `news/raw/macro_news.jsonl` | once |
| **Per-ticker** | stock OHLCV + technical indicators, merged with shared macro | `sources/stock.py` | `processed/panel_<T>.csv` | per ticker |
| **Per-ticker** | company news | `news/{fnspid,finnhub,alphavantage}.py` | `news/raw/*_<T>.jsonl` | per ticker |

The shared market/macro **universe is declared in config** (`configs/default.yaml` →
`market`), so assets can be added/removed without touching code. `sources/stock.py` reads
`macro_daily.csv` and merges it into each panel — adding a ticker never re-collects macro.

## Layout

```
data/
├── collect_shared.py     # entry point: all shared collection (run once)
├── collect_tickers.py    # entry point: all per-ticker collection (loops universe)
├── sources/              # building blocks composed by the orchestrators
│   ├── fetch.py          #   yfinance / FRED download helpers
│   ├── features.py       #   technical-indicator functions
│   ├── market.py         #   shared market + macro -> macro_daily.csv
│   └── stock.py          #   per-ticker OHLCV + indicators + macro merge
└── news/                 # news sources + curated event calendar
```

## Ticker universe

The per-ticker stages loop over `project.universe` in `configs/default.yaml`, which is
**either an inline list or a path to a file** (one ticker per line; `#` comments ignored):

```yaml
project:
  universe: [NVDA, AAPL]                       # inline (small sets)
  # universe: configs/universes/sp500.txt      # file (large / index sets)
```

Generate index files once and pin them in git (membership changes over time):

```bash
python -m mla.data.universe --index sp500       # -> configs/universes/sp500.txt
python -m mla.data.universe --index nasdaq100   # also: dow30
```

Bundled examples: `configs/universes/tech.txt` (hand-curated), plus any you generate.
Dotted tickers (`BRK.B`) are converted to the yfinance form (`BRK-B`). Override the
universe ad-hoc with `--tickers NVDA AAPL` on any per-ticker command.

## Run order — two commands

```bash
pip install -e .                          # makes the `mla` package importable
export FINNHUB_API_KEY=...  ALPHAVANTAGE_API_KEY=...   # for recent news (optional)

# 1) SHARED — run once (market + macro + event calendar + FNSPID ~22 GB stream)
python -m mla.data.collect_shared

# 2) PER-TICKER — loops over the universe (panels + recent news)
python -m mla.data.collect_tickers
```

`collect_shared` runs `market` → `event_calendar` → `fnspid` (the single ~22 GB pass that
also emits historical company news for the universe). `collect_tickers` runs `stock` →
`finnhub` → `alphavantage`; news steps are skipped if their API key is unset.

Useful flags: `collect_shared --skip-fnspid` (skip the big download),
`collect_tickers --skip-news` (panels only), `--tickers NVDA AAPL`, `--config ...`.

<details><summary>Run the individual modules instead</summary>

```bash
python -m mla.data.sources.market                 # shared market + macro
python -m mla.data.news.event_calendar    # shared events
python -m mla.data.news.fnspid            # shared macro news + historical company news
python -m mla.data.sources.stock                  # per-ticker panels
python -m mla.data.news.finnhub           # per-ticker recent news
python -m mla.data.news.alphavantage
```
</details>

All modules read `configs/default.yaml` (override with `configs/local.yaml` or `--config`).
Tickers default to `project.tickers`; the shared universe is `market.*`.

## Canonical store (source of truth)

Collected data is consolidated into one **SQLite store** at `data/store/mla.db`. The working
files above (`news/raw/*.jsonl`, panels, ...) are treated as **derived and disposable**: the
store is the source of truth, and the working files can be regenerated from it. This protects
the data — an accidental delete of a working file is recovered with one command.

```
collected files ──store_import──▶  data/store/mla.db  ──materialize──▶  working files
                                   (canonical, upsert)                  (derived, disposable)
```

What it holds: **news** (company + macro), **prices** (per-ticker OHLCV), and **series**
(cross-asset closes, treasury yields, VIX, FRED). It covers all three data types in the
pipeline.

| Command | Does |
|---|---|
| `python -m mla.data.store_import` | upsert existing working files (news + OHLCV + series) into the store — idempotent |
| `python -m mla.data.store` | print the **catalog**: per (ticker/series, source) first/last date and row count |
| `python -m mla.data.materialize` | rebuild working files from the store (recovery path) |

`materialize` regenerates: `news/raw/*.jsonl`, `raw/market_<T>.csv` (OHLCV), and
`processed/macro_daily.csv` (recomputed from stored series via the same feature builder the
collector uses). Per-ticker panels are then rebuilt by `mla.data.sources.stock` from the
restored `macro_daily.csv`.

Design:

- **Append/upsert only** — there is no delete path. News is immutable (`INSERT OR IGNORE`, so a
  re-import never duplicates or loses rows); prices/series are revisable (`ON CONFLICT … UPDATE`).
- **Auto-snapshot before any mutation** → `/vllm-workspace/backups/mla_<timestamp>.db`.
- **Catalog is a live VIEW**, so "which tickers exist and how far the data goes" is always
  accurate (example: it makes a missing-history gap like Meta's pre-rename `FB` news obvious).
- The DB is git-ignored (`data/store/`); back it up like any other large artifact.

> Recovery example: if `news/raw/company_NVDA.jsonl` is deleted,
> `python -m mla.data.materialize --tickers NVDA` rebuilds it from the store.

## API keys

`market`, `stock`, `fnspid`, `event_calendar` need no key. `finnhub` and `alphavantage`
read keys from the environment (`FINNHUB_API_KEY`, `ALPHAVANTAGE_API_KEY`). **Never commit
keys** — keep them in a local `.env` (git-ignored).

## Gotchas / notes

- **FRED daily series** (DGS10, etc.) time out on some networks, so daily rates come from
  yfinance treasury-yield indices (`^TNX/^FVX/^TYX/^IRX`); only monthly FRED series are used.
- **FNSPID is ~22 GB** and streamed once (constant memory); a dropped connection near the end
  still yields complete company news (the file is symbol-sorted).
- **News coverage**: dense from ~2007 (macro) / 2011 (company); pre-2011 is sparse, and 2024+
  has no macro news (FNSPID ends 2023) — the event calendar and macro features cover it.
- Keyword matching uses **word boundaries** to avoid substring false positives.
- `market`/`stock` collect from `market.collect_start` (2000 by default), earlier than the
  2011 training window, so rolling indicators have enough lookback.
