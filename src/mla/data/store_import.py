#!/usr/bin/env python3
"""Import existing working files into the canonical store (idempotent upsert).

Reads the already-collected ``news/raw/*.jsonl`` files and upserts them into the store. It is
**safe to re-run**: existing rows are ignored (news is immutable), so nothing is duplicated or
lost. Use this once to bootstrap the store from current data; afterwards
:mod:`mla.data.store_update` keeps it current and :mod:`mla.data.materialize` regenerates the
working files.

Run:
    python -m mla.data.store_import                 # all tickers in the config universe
    python -m mla.data.store_import --tickers NVDA AAPL
"""

import json
import argparse
from pathlib import Path
from typing import List

import pandas as pd

from mla.config import load_config, data_dir, resolve_universe
from mla.data import store

# working news file stem -> (scope, source). ``{t}`` is filled with the ticker.
COMPANY_SOURCES = {"company_{t}": "fnspid", "finnhub_{t}": "finnhub", "alphavantage_{t}": "alphavantage"}


def _num(v):
    """Returns a float, or ``None`` for NaN/blank (so SQLite stores NULL)."""
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else v


def _read_jsonl(fp: Path):
    """Yields parsed JSON objects from a ``.jsonl`` file (skips malformed lines)."""
    if not fp.exists():
        return
    for line in open(fp, encoding="utf-8"):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def import_company_news(conn, ddir: Path, ticker: str) -> int:
    """Imports one ticker's company news (FNSPID + Finnhub + AlphaVantage) into the store.

    Args:
        conn: Open store connection.
        ddir: Data directory.
        ticker: Ticker symbol.

    Returns:
        The number of rows newly inserted.
    """
    raw = ddir / "news" / "raw"
    added = 0
    for stem, source in COMPANY_SOURCES.items():
        rows = []
        for r in _read_jsonl(raw / f"{stem.format(t=ticker)}.jsonl"):
            d, title = (r.get("date") or "")[:10], (r.get("title") or "").strip()
            if not d or not title:
                continue
            extra = {k: r[k] for k in ("publisher", "url") if r.get(k)}
            rows.append({"scope": "company", "ticker": ticker, "date": d, "source": source,
                         "title": title, "summary": r.get("summary"), "url": r.get("url"),
                         "extra": extra or None})
        added += store.upsert_news(conn, rows)
    return added


def import_macro_news(conn, ddir: Path) -> int:
    """Imports the shared macro news (``macro_news.jsonl``) into the store.

    Args:
        conn: Open store connection.
        ddir: Data directory.

    Returns:
        The number of rows newly inserted.
    """
    rows = []
    for r in _read_jsonl(ddir / "news" / "raw" / "macro_news.jsonl"):
        d, title = (r.get("date") or "")[:10], (r.get("title") or "").strip()
        if not d or not title:
            continue
        extra = {k: r[k] for k in ("categories", "keywords", "symbol", "url") if r.get(k)}
        rows.append({"scope": "macro", "ticker": store.MACRO_TICKER, "date": d, "source": "fnspid",
                     "title": title, "summary": r.get("summary"), "url": r.get("url"),
                     "extra": extra or None})
    return store.upsert_news(conn, rows)


def import_prices(conn, ddir: Path, ticker: str) -> int:
    """Imports a ticker's OHLCV (``raw/market_<T>.csv``) into the store (upsert).

    Args:
        conn: Open store connection.
        ddir: Data directory.
        ticker: Ticker symbol.

    Returns:
        The number of rows inserted or updated (0 if the file is missing).
    """
    fp = ddir / "raw" / f"market_{ticker}.csv"
    if not fp.exists():
        return 0
    df = pd.read_csv(fp)
    rows = [{"ticker": ticker, "date": str(r["Date"])[:10],
             "open": _num(r.get("Open")), "high": _num(r.get("High")), "low": _num(r.get("Low")),
             "close": _num(r.get("Close")), "adj_close": _num(r.get("Adj Close")),
             "volume": _num(r.get("Volume"))} for _, r in df.iterrows()]
    return store.upsert_prices(conn, rows)


def import_series(conn, ddir: Path, cfg) -> int:
    """Imports shared market/macro time series into the store (upsert).

    Reads ``raw/market_<name>.csv`` (cross-asset closes), ``raw/rate_*.csv`` (yields) and
    ``raw/fred_*.csv`` (monthly macro). Per-ticker ``market_<TICKER>.csv`` files are skipped —
    those are OHLCV handled by :func:`import_prices`.

    Args:
        conn: Open store connection.
        ddir: Data directory.
        cfg: Loaded configuration (used to tell tickers from cross-asset names).

    Returns:
        The total number of series rows inserted or updated.
    """
    universe = {t.upper() for t in resolve_universe(cfg)}
    total = 0
    for fp in sorted((ddir / "raw").glob("*.csv")):
        stem = fp.stem
        if stem.startswith("market_"):
            name = stem[len("market_"):]
            if name.upper() in universe:          # per-ticker OHLCV -> prices, not a series
                continue
            df, date_col, val_col = pd.read_csv(fp), "Date", "Close"
        elif stem.startswith("rate_"):
            name = stem[len("rate_"):]
            df, date_col, val_col = pd.read_csv(fp), "Date", "Close"
        elif stem.startswith("fred_"):
            name = stem[len("fred_"):]
            df = pd.read_csv(fp)
            date_col = "DATE" if "DATE" in df.columns else "Date"
            val_col = [c for c in df.columns if c not in ("DATE", "Date")][0]
        else:
            continue
        rows = [{"name": name, "date": str(r[date_col])[:10], "value": _num(r[val_col])}
                for _, r in df.iterrows()]
        total += store.upsert_series(conn, rows)
    return total


def main() -> None:
    """Bootstraps the store from existing working files, then prints the catalog."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.universe")
    ap.add_argument("--skip-macro", action="store_true", help="skip macro news + shared series")
    ap.add_argument("--news-only", action="store_true", help="skip prices/series (news only)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    backups = ddir / "store" / "backups"          # gitignored (under data/store/)
    snap = store.snapshot(ddir, backups)        # back up the DB before mutating (if it exists)
    if snap:
        print(f">> snapshot -> {snap}")
    conn = store.connect(ddir)

    tickers = args.tickers or resolve_universe(cfg)
    if not args.skip_macro:
        print(f">> macro news: +{import_macro_news(conn, ddir)} rows")
    for t in tickers:
        print(f">> {t} company news: +{import_company_news(conn, ddir, t)} rows")

    if not args.news_only:
        for t in tickers:
            print(f">> {t} prices (OHLCV): +{import_prices(conn, ddir, t)} rows")
        if not args.skip_macro:
            print(f">> shared series (market/rate/fred): +{import_series(conn, ddir, cfg)} rows")

    print("\n== store catalog ==")
    store.print_catalog(conn)


if __name__ == "__main__":
    main()
