#!/usr/bin/env python3
"""Stage 1 (news) - company news + pre-computed sentiment from Alpha Vantage.

``NEWS_SENTIMENT`` history goes back to ~2022. The free tier allows 25 requests/day, so
one large window is queried per year (up to 1000 articles each). Supplements 2024+ and
adds sentiment labels.
Output: ``<data_dir>/news/raw/alphavantage_<TICKER>.jsonl``.

Requires the ``ALPHAVANTAGE_API_KEY`` environment variable
(free key at https://www.alphavantage.co).

Run:
    export ALPHAVANTAGE_API_KEY=...
    python -m mla.data.news.alphavantage --years 2024 2025 2026
"""

import json
import time
import argparse
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import requests
from tqdm import tqdm

from mla.config import load_config, data_dir, require_env, resolve_universe


def fetch_window(symbol: str, time_from: str, time_to: str, key: str, retries: int = 4) -> list:
    """Fetches one time window from the NEWS_SENTIMENT endpoint.

    Args:
        symbol: Ticker symbol.
        time_from: Start timestamp (``YYYYMMDDTHHMM``).
        time_to: End timestamp (``YYYYMMDDTHHMM``).
        key: Alpha Vantage API key.
        retries: Number of attempts.

    Returns:
        The ``feed`` list of article dicts (empty on failure or rate-limit notice).
    """
    url = "https://www.alphavantage.co/query"
    params = {"function": "NEWS_SENTIMENT", "tickers": symbol,
              "time_from": time_from, "time_to": time_to,
              "limit": 1000, "sort": "EARLIEST", "apikey": key}
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=40)
            r.raise_for_status()
            d = r.json()
            if "feed" in d:
                return d["feed"]
            print(f"    [{symbol} {time_from}] note: {str(list(d.values())[0])[:80] if d else 'empty'}", flush=True)
            return []
        except Exception as e:
            print(f"    [{symbol} {time_from}] {i + 1} failed: {repr(e)[:70]}", flush=True)
            time.sleep(3 * (i + 1))
    return []


def ticker_sent(article: dict, symbol: str) -> Tuple[Optional[str], Optional[str]]:
    """Extracts the per-ticker sentiment for ``symbol`` from an article.

    Args:
        article: An Alpha Vantage article dict.
        symbol: Ticker symbol to look up.

    Returns:
        A ``(label, score)`` tuple, or ``(None, None)`` if not present.
    """
    for ts in article.get("ticker_sentiment", []):
        if ts.get("ticker") == symbol:
            return ts.get("ticker_sentiment_label"), ts.get("ticker_sentiment_score")
    return None, None


def collect(tickers: Iterable[str], years: List[int], key: str, out_dir: Path) -> None:
    """Collects news + sentiment for each ticker and writes JSONL files.

    Args:
        tickers: Ticker symbols to collect.
        years: Calendar years to query (one window each).
        key: Alpha Vantage API key.
        out_dir: Output directory for the ``.jsonl`` files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for sym in tqdm(list(tickers), desc="alphavantage", unit="ticker"):
        seen, rows = set(), []
        for y in tqdm(years, desc=sym, unit="yr", leave=False):
            for a in fetch_window(sym, f"{y}0101T0000", f"{y}1231T2359", key):
                url = a.get("url", "")
                if url in seen:
                    continue
                seen.add(url)
                tp = a.get("time_published", "")  # YYYYMMDDTHHMMSS
                date = f"{tp[:4]}-{tp[4:6]}-{tp[6:8]}" if len(tp) >= 8 else ""
                tlabel, tscore = ticker_sent(a, sym)
                rows.append({
                    "date": date, "ticker": sym,
                    "title": (a.get("title") or "").strip(),
                    "summary": (a.get("summary") or "").strip(),
                    "publisher": a.get("source") or "", "url": url,
                    "overall_sentiment_label": a.get("overall_sentiment_label"),
                    "overall_sentiment_score": a.get("overall_sentiment_score"),
                    "ticker_sentiment_label": tlabel,
                    "ticker_sentiment_score": tscore,
                })
            time.sleep(1.0)
        rows.sort(key=lambda x: x["date"])
        path = out_dir / f"alphavantage_{sym}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        dr = (rows[0]["date"], rows[-1]["date"]) if rows else ("-", "-")
        tqdm.write(f">> {sym}: {len(rows)} rows  {dr[0]}~{dr[1]}  -> {path}")


def main() -> None:
    """Parses arguments, loads config, and collects Alpha Vantage news."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+")
    ap.add_argument("--years", nargs="+", type=int, default=[2024, 2025, 2026])
    args = ap.parse_args()

    cfg = load_config(args.config)
    collect(
        tickers=args.tickers or resolve_universe(cfg),
        years=args.years,
        key=require_env("ALPHAVANTAGE_API_KEY"),
        out_dir=data_dir(cfg) / "news" / "raw",
    )


if __name__ == "__main__":
    main()
