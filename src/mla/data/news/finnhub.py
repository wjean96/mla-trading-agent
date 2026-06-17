#!/usr/bin/env python3
"""Stage 1 (news) - recent company news from Finnhub (free tier).

Supplements FNSPID (which ends ~2023) with recent company news.
Output: ``<data_dir>/news/raw/finnhub_<TICKER>.jsonl``.

Requires the ``FINNHUB_API_KEY`` environment variable (free key at https://finnhub.io).

Run:
    export FINNHUB_API_KEY=...
    python -m mla.data.news.finnhub --months 12
"""

import json
import time
import argparse
import datetime as dt
from pathlib import Path
from typing import Iterable, List, Tuple

import requests
from tqdm import tqdm

from mla.config import load_config, data_dir, require_env, resolve_universe


def month_windows(months: int, as_of: dt.date) -> List[Tuple[str, str]]:
    """Splits the last N months into 30-day query windows.

    Args:
        months: Number of months back from ``as_of`` to cover.
        as_of: End date of the most recent window.

    Returns:
        A list of ``(from_iso, to_iso)`` date-string pairs, most recent first.
    """
    wins, end = [], as_of
    while (as_of - end).days <= months * 31:
        start = end - dt.timedelta(days=30)
        wins.append((start.isoformat(), end.isoformat()))
        end = start - dt.timedelta(days=1)
    return wins


def fetch(symbol: str, frm: str, to: str, key: str, retries: int = 4) -> list:
    """Fetches one window of company news from Finnhub.

    Args:
        symbol: Ticker symbol.
        frm: Window start date (``YYYY-MM-DD``).
        to: Window end date (``YYYY-MM-DD``).
        key: Finnhub API key.
        retries: Number of attempts (with back-off on HTTP 429).

    Returns:
        The list of article dicts (empty on failure).
    """
    url = "https://finnhub.io/api/v1/company-news"
    params = {"symbol": symbol, "from": frm, "to": to, "token": key}
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"    [{symbol} {frm}] {i + 1} failed: {repr(e)[:70]}", flush=True)
            time.sleep(2 * (i + 1))
    return []


def collect(tickers: Iterable[str], months: int, as_of: dt.date, key: str, out_dir: Path) -> None:
    """Collects recent company news for each ticker and writes JSONL files.

    Args:
        tickers: Ticker symbols to collect.
        months: How many months back to cover.
        as_of: End date of the collection window.
        key: Finnhub API key.
        out_dir: Output directory for the ``.jsonl`` files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tickers = list(tickers)
    for sym in tqdm(tickers, desc="finnhub", unit="ticker"):
        seen, rows = set(), []
        windows = month_windows(months, as_of)
        for frm, to in tqdm(windows, desc=sym, unit="win", leave=False):
            for a in fetch(sym, frm, to, key):
                url = a.get("url", "")
                if url in seen:
                    continue
                seen.add(url)
                ts = a.get("datetime", 0)
                date = dt.datetime.fromtimestamp(ts, dt.UTC).date().isoformat() if ts else ""
                rows.append({
                    "date": date, "ticker": sym,
                    "title": a.get("headline", "").strip(),
                    "summary": a.get("summary", "").strip(),
                    "publisher": a.get("source", ""), "url": url,
                })
            time.sleep(1.1)  # Respect the 60 req/min limit.
        rows.sort(key=lambda x: x["date"])
        path = out_dir / f"finnhub_{sym}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        dr = (rows[0]["date"], rows[-1]["date"]) if rows else ("-", "-")
        tqdm.write(f">> {sym}: {len(rows)} rows  {dr[0]}~{dr[1]}  -> {path}")


def main() -> None:
    """Parses arguments, loads config, and collects Finnhub news."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+")
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--as-of", default=dt.date.today().isoformat(), help="end date (YYYY-MM-DD)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    collect(
        tickers=args.tickers or resolve_universe(cfg),
        months=args.months,
        as_of=dt.date.fromisoformat(args.as_of),
        key=require_env("FINNHUB_API_KEY"),
        out_dir=data_dir(cfg) / "news" / "raw",
    )


if __name__ == "__main__":
    main()
