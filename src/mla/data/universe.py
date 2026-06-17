#!/usr/bin/env python3
"""Generate a universe file from a stock index's constituents.

Fetches the current constituents of a well-known index from Wikipedia and writes them to a
text file (one ticker per line) that ``project.universe`` can point to. Pin the generated
file in git for reproducibility (index membership changes over time).

Dotted tickers (e.g. ``BRK.B``) are converted to the yfinance form (``BRK-B``).

Run:
    python -m mla.data.universe --index sp500
    python -m mla.data.universe --index nasdaq100 --out configs/universes/nasdaq100.txt
"""

import argparse
import io
from pathlib import Path
from typing import List

import pandas as pd
import requests

from mla.config import ROOT

# index -> Wikipedia page that contains a constituents table.
SOURCES = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "nasdaq100": "https://en.wikipedia.org/wiki/Nasdaq-100",
    "dow30": "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average",
}


def fetch_constituents(index: str) -> List[str]:
    """Scrapes the constituent tickers of an index from Wikipedia.

    Args:
        index: One of the keys in :data:`SOURCES`.

    Returns:
        A sorted, de-duplicated list of yfinance-style ticker symbols.

    Raises:
        SystemExit: If the index is unknown or no constituents table is found.
    """
    if index not in SOURCES:
        raise SystemExit(f"unknown index '{index}'. choose from: {', '.join(SOURCES)}")
    # Wikipedia blocks the default urllib User-Agent, so fetch with requests first.
    headers = {"User-Agent": "Mozilla/5.0 (mla-trading-agent universe fetcher)"}
    html = requests.get(SOURCES[index], headers=headers, timeout=30).text
    tables = pd.read_html(io.StringIO(html))
    best: List[str] = []
    for t in tables:
        for col in ("Symbol", "Ticker"):
            if col in t.columns and len(t) >= 25:
                syms = [str(s).strip().replace(".", "-") for s in t[col] if str(s).strip()]
                if len(syms) > len(best):
                    best = syms
    if not best:
        raise SystemExit(f"could not find a constituents table for '{index}'")
    return sorted(set(best))


def main() -> None:
    """Parses arguments and writes the generated universe file."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", required=True, choices=list(SOURCES))
    ap.add_argument("--out", help="output path (default: configs/universes/<index>.txt)")
    args = ap.parse_args()

    tickers = fetch_constituents(args.index)
    out = Path(args.out) if args.out else ROOT / "configs" / "universes" / f"{args.index}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = f"# {args.index} constituents from Wikipedia ({SOURCES[args.index]})\n# {len(tickers)} tickers\n"
    out.write_text(header + "\n".join(tickers) + "\n", encoding="utf-8")
    print(f">> {args.index}: {len(tickers)} tickers -> {out}")


if __name__ == "__main__":
    main()
