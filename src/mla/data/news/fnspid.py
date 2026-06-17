#!/usr/bin/env python3
"""Stage 1 (news) - FNSPID streaming filter.

Streams the FNSPID NASDAQ news file (~22 GB) once and produces two outputs without
storing the full file (constant memory):

    company news: rows whose ``Stock_symbol`` is a target ticker
        -> ``<data_dir>/news/raw/company_<TICKER>.jsonl``
    macro news: rows whose title matches a macro keyword (see :mod:`lexicon`)
        -> ``<data_dir>/news/raw/macro_news.jsonl`` (capped per day)

The file is symbol-sorted, so target tickers finish early; a dropped connection near the
end still yields complete company news.

Run:
    python -m mla.data.news.fnspid
    python -m mla.data.news.fnspid --tickers NVDA AAPL --max-macro-per-day 15
"""

import io
import csv
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set

import requests
from tqdm import tqdm

from mla.config import load_config, data_dir, resolve_universe
from mla.data.news.lexicon import match_macro

URL = ("https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/"
       "Stock_news/nasdaq_exteral_data.csv")

csv.field_size_limit(10 * 1024 * 1024)  # Article bodies can be very long.


def open_stream(retries: int = 5) -> requests.Response:
    """Opens a streaming GET request to the FNSPID file.

    Args:
        retries: Number of connection attempts.

    Returns:
        A streaming :class:`requests.Response` with decoded raw content.

    Raises:
        RuntimeError: If the stream cannot be opened after all retries.
    """
    for i in range(retries):
        try:
            r = requests.get(URL, stream=True, timeout=60)
            r.raise_for_status()
            r.raw.decode_content = True
            return r
        except Exception as e:
            print(f"  stream open failed {i + 1}: {repr(e)[:80]}", flush=True)
            time.sleep(3 * (i + 1))
    raise RuntimeError("failed to open FNSPID stream")


def best_summary(row: Dict[str, str]) -> str:
    """Returns the best available summary for an FNSPID row.

    Args:
        row: A CSV row as a dict.

    Returns:
        A pre-computed extractive summary if present, else the first 500 characters of
        the article body.
    """
    for k in ("Textrank_summary", "Lsa_summary", "Lexrank_summary", "Luhn_summary"):
        v = row.get(k)
        if v and v.strip():
            return v.strip()
    return (row.get("Article") or "").strip()[:500]


def _resilient(reader):
    """Yields rows, swallowing a mid-stream drop of the ~22 GB FNSPID file.

    The Hugging Face CDN sometimes closes the connection before EOF. Because the file is
    sorted by symbol, target-ticker company news is typically already complete when this
    happens; the loop then ends normally and whatever was collected is written.

    Args:
        reader: A ``csv.DictReader`` over the streamed file.

    Yields:
        One CSV row dict at a time.
    """
    try:
        for row in reader:
            yield row
    except Exception as e:
        tqdm.write(f"   [warning] FNSPID stream ended early ({type(e).__name__}); "
                   f"keeping the rows collected so far.")


# FNSPID stores some companies under an old ticker. Map source symbol -> output ticker so the
# history lands in the right file (e.g. Meta's pre-2022 news is under "FB").
SYMBOL_ALIASES = {"FB": "META"}


def filter_stream(targets: Set[str], out_dir: Path, max_macro_per_day: int,
                  skip_macro: bool = False, stop_after: str | None = None) -> None:
    """Streams FNSPID once and writes company and macro news.

    Args:
        targets: Upper-cased output tickers to keep as company news. Source symbols are mapped
            through :data:`SYMBOL_ALIASES` first (so ``FB`` rows land in ``company_META.jsonl``).
        out_dir: Directory to write the ``.jsonl`` outputs into.
        max_macro_per_day: Maximum macro-news rows kept per calendar day.
        skip_macro: If set, do not collect macro news (e.g. a targeted backfill that already
            has macro).
        stop_after: If set, stop streaming once a target has been collected and a source symbol
            sorting after this value is reached. The file is symbol-sorted, so an early ticker
            (e.g. ``FB``) finishes well before EOF — this avoids downloading the whole ~22 GB.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_files = {t: open(out_dir / f"company_{t}.jsonl", "w", encoding="utf-8") for t in targets}
    macro_f = None if skip_macro else open(out_dir / "macro_news.jsonl", "w", encoding="utf-8")
    macro_day_count, comp_count, n, t0 = defaultdict(int), defaultdict(int), 0, time.time()
    stop = stop_after.upper() if stop_after else None
    seen_target = False

    r = open_stream()
    reader = csv.DictReader(io.TextIOWrapper(r.raw, encoding="utf-8", errors="replace"))
    # total is unknown (streaming ~22 GB); the bar shows rows/s + a live company/macro count.
    # _resilient() keeps a partial result if the CDN drops the connection before EOF.
    pbar = tqdm(_resilient(reader), desc="FNSPID", unit=" rows", unit_scale=True)
    for row in pbar:
        n += 1
        if n % 200_000 == 0:
            pbar.set_postfix(company=sum(comp_count.values()), macro=sum(macro_day_count.values()))
        date = (row.get("Date") or "")[:10]
        if not date or date[0] not in "12":
            continue
        title = (row.get("Article_title") or "").strip()
        if not title:
            continue
        sym = (row.get("Stock_symbol") or "").strip().upper()
        out_t = SYMBOL_ALIASES.get(sym, sym)

        # symbol-sorted file: once we've collected the target and moved past it, we can stop.
        if stop and seen_target and sym and sym > stop:
            tqdm.write(f"   [early stop] passed '{stop}' after collecting targets.")
            break

        if out_t in targets:
            comp_files[out_t].write(json.dumps({
                "date": date, "ticker": out_t, "title": title,
                "summary": best_summary(row),
                "publisher": (row.get("Publisher") or "").strip(),
                "url": (row.get("Url") or "").strip(),
            }, ensure_ascii=False) + "\n")
            comp_count[out_t] += 1
            seen_target = True

        if macro_f is not None:
            hits = match_macro(title)
            if hits and macro_day_count[date] < max_macro_per_day:
                macro_f.write(json.dumps({
                    "date": date, "title": title, "summary": best_summary(row),
                    "categories": sorted({c for c, _ in hits}),
                    "keywords": sorted({k for _, k in hits}),
                    "symbol": sym, "url": (row.get("Url") or "").strip(),
                }, ensure_ascii=False) + "\n")
                macro_day_count[date] += 1

    for f in comp_files.values():
        f.close()
    if macro_f is not None:
        macro_f.close()
    print(f"\n>> done: {n:,} rows, {time.time() - t0:.0f}s")
    print(f"   company: {dict(comp_count)}")
    if not skip_macro:
        print(f"   macro: {sum(macro_day_count.values()):,} rows over {len(macro_day_count):,} days")


def main() -> None:
    """Parses arguments, loads config, and runs the streaming filter."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="company-news tickers (default: config ticker)")
    ap.add_argument("--max-macro-per-day", type=int, default=15)
    ap.add_argument("--skip-macro", action="store_true", help="company news only (macro already collected)")
    ap.add_argument("--stop-after", help="stop once past this source symbol (e.g. FB) — saves bandwidth")
    args = ap.parse_args()

    cfg = load_config(args.config)
    targets = {t.upper() for t in (args.tickers or resolve_universe(cfg))}
    filter_stream(targets, data_dir(cfg) / "news" / "raw", args.max_macro_per_day,
                  skip_macro=args.skip_macro, stop_after=args.stop_after)


if __name__ == "__main__":
    main()
