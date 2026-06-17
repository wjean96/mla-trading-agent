#!/usr/bin/env python3
"""Stage 1 - collect all PER-TICKER data in one step (loops over the universe).

For every ticker in ``project.tickers`` (or ``--tickers``):

  1. stock OHLCV + technical indicators + shared-macro merge -> processed/panel_<T>.csv
  2. recent company news from Finnhub        -> news/raw/finnhub_<T>.jsonl
  3. recent company news from Alpha Vantage  -> news/raw/alphavantage_<T>.jsonl

Run :mod:`mla.data.collect_shared` first (it writes ``macro_daily.csv``, which step 1
merges in). Steps 2-3 run only if the matching API key is set; otherwise they are skipped.

Run:
    export FINNHUB_API_KEY=...  ALPHAVANTAGE_API_KEY=...
    python -m mla.data.collect_tickers
    python -m mla.data.collect_tickers --tickers NVDA AAPL --skip-news
"""

import os
import argparse
import datetime as dt

from mla.config import load_config, data_dir, resolve_universe
from mla.data.sources.stock import collect as collect_stock
from mla.data.news.finnhub import collect as collect_finnhub
from mla.data.news.alphavantage import collect as collect_alphavantage


def main() -> None:
    """Parses arguments, loads config, and runs the per-ticker collection steps."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.tickers")
    ap.add_argument("--start", help="default: market.collect_start")
    ap.add_argument("--finnhub-months", type=int, default=12)
    ap.add_argument("--av-years", nargs="+", type=int, default=[2024, 2025, 2026])
    ap.add_argument("--skip-news", action="store_true", help="only build panels (no news)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    tickers = args.tickers or resolve_universe(cfg)
    start = args.start or dict(cfg.market).get("collect_start", "2000-01-01")
    news_raw = ddir / "news" / "raw"

    print("== per-ticker 1: stock panels ==")
    collect_stock(tickers, start, ddir)

    if args.skip_news:
        print("== per-ticker 2-3: news  [skipped] ==")
        return

    fk = os.environ.get("FINNHUB_API_KEY")
    if fk:
        print("== per-ticker 2: Finnhub recent news ==")
        collect_finnhub(tickers, args.finnhub_months, dt.date.today(), fk, news_raw)
    else:
        print("== per-ticker 2: Finnhub  [skipped: FINNHUB_API_KEY not set] ==")

    ak = os.environ.get("ALPHAVANTAGE_API_KEY")
    if ak:
        print("== per-ticker 3: Alpha Vantage news + sentiment ==")
        collect_alphavantage(tickers, args.av_years, ak, news_raw)
    else:
        print("== per-ticker 3: Alpha Vantage  [skipped: ALPHAVANTAGE_API_KEY not set] ==")

    print("\n>> per-ticker collection done.")


if __name__ == "__main__":
    main()
