#!/usr/bin/env python3
"""Stage 1 (per-ticker) - stock OHLCV + technical indicators -> panel.

For each ticker in the universe: downloads OHLCV, computes technical indicators
(:mod:`mla.data.sources.features`), and merges the **shared** macro frame produced by
:mod:`mla.data.sources.market` into a single per-ticker panel.

Run :mod:`mla.data.sources.market` first (it writes ``processed/macro_daily.csv``).

Outputs (under ``<data_dir>``):
    raw/market_<TICKER>.csv: raw OHLCV.
    processed/panel_<TICKER>.{csv,parquet}: technicals merged with shared macro.

Run:
    python -m mla.data.sources.stock
    python -m mla.data.sources.stock --tickers NVDA AAPL --start 2000-01-01
"""

import argparse
import warnings
from pathlib import Path
from typing import Iterable

warnings.filterwarnings("ignore")
import pandas as pd
from tqdm import tqdm

from mla.config import load_config, data_dir, resolve_universe
from mla.data.sources.fetch import fetch_yf
from mla.data.sources.features import add_stock_features


def load_macro(ddir: Path) -> pd.DataFrame:
    """Loads the shared macro frame written by :mod:`mla.data.sources.market`.

    Args:
        ddir: Data directory.

    Returns:
        The macro frame indexed by date.

    Raises:
        SystemExit: If ``processed/macro_daily.csv`` is missing.
    """
    path = ddir / "processed" / "macro_daily.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found - run `python -m mla.data.sources.market` first.")
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")


def build_panel(ticker: str, start: str, macro: pd.DataFrame, ddir: Path) -> None:
    """Builds and writes one ticker's panel (technicals + shared macro).

    Args:
        ticker: Ticker symbol.
        start: Collection start date as ``YYYY-MM-DD``.
        macro: The shared macro frame from :func:`load_macro`.
        ddir: Data directory.
    """
    df = fetch_yf(ticker, start)
    if df is None:
        tqdm.write(f"   [skip] {ticker}: download failed")
        return
    raw, proc = ddir / "raw", ddir / "processed"
    raw.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw / f"market_{ticker}.csv")

    panel = add_stock_features(df).join(macro, how="left")
    panel.index.name = "date"
    panel.insert(0, "ticker", ticker)
    panel.to_csv(proc / f"panel_{ticker}.csv")
    try:
        panel.to_parquet(proc / f"panel_{ticker}.parquet")
    except Exception as e:
        print(f"   (skipped parquet: {repr(e)[:60]})")
    usable = panel.dropna(subset=["ma60", "rsi_14"])
    tqdm.write(f"   panel_{ticker}: {panel.shape[0]} rows x {panel.shape[1]} cols "
               f"({len(usable)} usable, {usable.index.min().date()}~{usable.index.max().date()})")


def collect(tickers: Iterable[str], start: str, ddir: Path) -> None:
    """Builds panels for every ticker.

    Args:
        tickers: Ticker symbols.
        start: Collection start date as ``YYYY-MM-DD``.
        ddir: Data directory.
    """
    macro = load_macro(ddir)
    tickers = list(tickers)
    for t in tqdm(tickers, desc="panels", unit="ticker"):
        build_panel(t, start, macro, ddir)
    print(f">> done ({len(tickers)} tickers). see {ddir / 'processed'}")


def main() -> None:
    """Parses arguments, loads config, and builds per-ticker panels."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.tickers")
    ap.add_argument("--start", help="default: market.collect_start in config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    start = args.start or dict(cfg.market).get("collect_start", "2000-01-01")
    collect(args.tickers or resolve_universe(cfg), start, data_dir(cfg))


if __name__ == "__main__":
    main()
