#!/usr/bin/env python3
"""Regenerate working files from the canonical store (the recovery path).

The pipeline reads ``news/raw/*.jsonl``; those files are **derived** from the store. If they
are ever deleted or corrupted, this rebuilds them from ``store/mla.db`` — so an accidental
delete of the working files is harmless as long as the store is intact.

Run:
    python -m mla.data.materialize                  # all tickers in the config universe
    python -m mla.data.materialize --tickers NVDA AAPL
"""

import json
import argparse
from pathlib import Path
from typing import List

import pandas as pd

from mla.config import load_config, data_dir, resolve_universe
from mla.data import store
from mla.data.sources.market import build_macro_frame

# store source -> working file stem for company news (inverse of store_import.COMPANY_SOURCES).
COMPANY_OUT = {"fnspid": "company_{t}", "finnhub": "finnhub_{t}", "alphavantage": "alphavantage_{t}"}

# OHLCV column order in the working market_<T>.csv files.
OHLCV_COLS = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]
_STORE_TO_COL = {"adj_close": "Adj Close", "close": "Close", "high": "High",
                 "low": "Low", "open": "Open", "volume": "Volume"}


def _write_jsonl(fp: Path, rows) -> int:
    """Writes rows as a ``.jsonl`` file and returns the count."""
    fp.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(fp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _news_row_to_working(r: store.sqlite3.Row) -> dict:
    """Converts a stored news row to the working ``.jsonl`` shape (re-expands ``extra``)."""
    out = {"date": r["date"], "title": r["title"], "summary": r["summary"], "url": r["url"]}
    if r["extra"]:
        try:
            out.update(json.loads(r["extra"]))
        except json.JSONDecodeError:
            pass
    return out


def materialize_company(conn, ddir: Path, ticker: str) -> int:
    """Rebuilds a ticker's company news ``.jsonl`` files from the store.

    Args:
        conn: Open store connection.
        ddir: Data directory.
        ticker: Ticker symbol.

    Returns:
        Total rows written across that ticker's source files.
    """
    raw = ddir / "news" / "raw"
    total = 0
    for source, stem in COMPANY_OUT.items():
        rows = conn.execute(
            "SELECT * FROM news WHERE scope='company' AND ticker=? AND source=? ORDER BY date",
            (ticker, source)).fetchall()
        if not rows:
            continue
        out = ({**_news_row_to_working(r), "ticker": ticker} for r in rows)
        total += _write_jsonl(raw / f"{stem.format(t=ticker)}.jsonl", out)
    return total


def materialize_macro_news(conn, ddir: Path) -> int:
    """Rebuilds ``macro_news.jsonl`` from the store."""
    rows = conn.execute(
        "SELECT * FROM news WHERE scope='macro' ORDER BY date").fetchall()
    out = (_news_row_to_working(r) for r in rows)
    return _write_jsonl(ddir / "news" / "raw" / "macro_news.jsonl", out)


def materialize_prices(conn, ddir: Path, ticker: str) -> int:
    """Rebuilds a ticker's OHLCV file (``raw/market_<T>.csv``) from the store.

    Args:
        conn: Open store connection.
        ddir: Data directory.
        ticker: Ticker symbol.

    Returns:
        The number of rows written.
    """
    rows = conn.execute("SELECT * FROM prices WHERE ticker=? ORDER BY date", (ticker,)).fetchall()
    if not rows:
        return 0
    df = pd.DataFrame([{"Date": r["date"], **{c: r[k] for k, c in _STORE_TO_COL.items()}}
                       for r in rows])[["Date"] + OHLCV_COLS]
    out = ddir / "raw" / f"market_{ticker}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return len(df)


def _series_dict(conn, names) -> dict:
    """Builds a ``name -> pandas Series`` (date-indexed) for the given series names."""
    out = {}
    for n in names:
        rows = conn.execute("SELECT date, value FROM series WHERE name=? ORDER BY date",
                            (n,)).fetchall()
        if rows:
            out[n] = pd.Series([r["value"] for r in rows],
                               index=pd.to_datetime([r["date"] for r in rows]), name=n)
    return out


def materialize_macro_daily(conn, ddir: Path, cfg) -> int:
    """Rebuilds ``processed/macro_daily.csv`` from stored series via :func:`build_macro_frame`.

    Series are bucketed (price / rate / vix / fred) using the ``market`` config, then fed to
    the same feature builder the collector uses, so the regenerated frame matches the original.

    Args:
        conn: Open store connection.
        ddir: Data directory.
        cfg: Loaded configuration (``market`` section).

    Returns:
        The number of rows in the regenerated frame.
    """
    m = cfg.market
    price = _series_dict(conn, list(m.get("price_assets", {}).keys()))
    rate = _series_dict(conn, list(m.get("rate_assets", {}).keys()))
    fred = _series_dict(conn, list(m.get("fred", {}).keys()))
    vix = _series_dict(conn, ["vix"]).get("vix")
    macro = build_macro_frame(price, rate, vix, fred, term_spread=m.get("term_spread"))
    out = ddir / "processed" / "macro_daily.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    macro.to_csv(out)
    return len(macro)


def main() -> None:
    """Regenerates working news files from the store."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.universe")
    ap.add_argument("--skip-macro", action="store_true", help="skip macro news + macro_daily")
    ap.add_argument("--news-only", action="store_true", help="skip prices/macro_daily (news only)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    conn = store.connect(ddir)
    tickers = args.tickers or resolve_universe(cfg)

    if not args.skip_macro:
        print(f">> macro_news.jsonl: {materialize_macro_news(conn, ddir)} rows")
    for t in tickers:
        print(f">> {t} company news: {materialize_company(conn, ddir, t)} rows")

    if not args.news_only:
        for t in tickers:
            print(f">> {t} market_{t}.csv (OHLCV): {materialize_prices(conn, ddir, t)} rows")
        if not args.skip_macro:
            print(f">> macro_daily.csv: {materialize_macro_daily(conn, ddir, cfg)} rows")


if __name__ == "__main__":
    main()
