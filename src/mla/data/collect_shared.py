#!/usr/bin/env python3
"""Stage 1 - collect all SHARED data in one step.

Runs every collection that is shared across the whole universe (independent of which
tickers you train on), in order:

  1. market + macro                  -> processed/macro_daily.csv   (mla.data.sources.market)
  2. curated event calendar          -> news/event_context_daily.csv (mla.data.news.event_calendar)
  3. FNSPID stream (run once)        -> news/raw/macro_news.jsonl
                                        + news/raw/company_<T>.jsonl for the universe

FNSPID is a single ~22 GB pass, so it lives here (shared, run once) and also emits the
historical company news for every ticker in the universe. Recent company news
(Finnhub / Alpha Vantage) is collected per-ticker by :mod:`mla.data.collect_tickers`.

Run:
    python -m mla.data.collect_shared
    python -m mla.data.collect_shared --skip-fnspid     # skip the ~22 GB download
"""

import argparse

from mla.config import load_config, data_dir, resolve_universe
from mla.data.sources.market import collect_market
from mla.data.news import event_calendar, fnspid


def main() -> None:
    """Parses arguments, loads config, and runs the shared collection steps."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--start", help="collection start (default: market.collect_start)")
    ap.add_argument("--end", help="event-calendar end (default: project.end)")
    ap.add_argument("--max-macro-per-day", type=int, default=15)
    ap.add_argument("--skip-fnspid", action="store_true", help="skip the ~22 GB FNSPID stream")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    market_cfg = dict(cfg.market)
    start = args.start or market_cfg.get("collect_start", "2000-01-01")
    end = args.end or cfg.project.end
    tickers = {t.upper() for t in resolve_universe(cfg)}

    print("== shared 1/3: market + macro ==")
    collect_market(market_cfg, start, ddir)

    print("== shared 2/3: event calendar ==")
    event_calendar.build(ddir / "news", start, end)

    if args.skip_fnspid:
        print("== shared 3/3: FNSPID  [skipped] ==")
    else:
        print("== shared 3/3: FNSPID (macro + historical company news, ~22 GB) ==")
        fnspid.filter_stream(tickers, ddir / "news" / "raw", args.max_macro_per_day)

    print("\n>> shared collection done.")


if __name__ == "__main__":
    main()
