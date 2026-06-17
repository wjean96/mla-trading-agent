#!/usr/bin/env python3
"""Stage 1 (news) - curated market-event calendar.

Major regime-shifting events (war / pandemic / crisis / monetary) are fixed by hand as
date-range + type + severity + description, so the macro-event context is a rule rather
than an LLM hallucination.

Outputs (under ``<data_dir>/news``):
    event_calendar.json: the event list.
    event_context_daily.csv: daily expansion, merged into the panel later.

Run:
    python -m mla.data.news.event_calendar --start 2000-01-01 --end 2026-06-06
"""

import csv
import json
import argparse
import datetime as dt
from pathlib import Path
from typing import List

# Each entry: (name, start, end, type, severity, description).
# severity: 1 = mild, 2 = moderate, 3 = severe.
# type: financial_crisis | geopolitical | war | pandemic | monetary | inflation | trade.
EVENTS = [
    ("dotcom_crash",        "2000-03-10", "2002-10-09", "financial_crisis", 3,
     "Dot-com bust - a multi-year bear market (NASDAQ ~-78% from peak)."),
    ("sept_11",             "2001-09-11", "2001-09-21", "geopolitical", 3,
     "9/11 attacks - US markets closed 4 days, then sold off; safe havens rallied."),
    ("iraq_war",            "2003-03-20", "2003-05-01", "war", 2,
     "Start of the Iraq war - oil volatility; equities rebounded after the invasion."),
    ("gfc",                 "2007-08-01", "2009-03-09", "financial_crisis", 3,
     "Global financial crisis - subprime / Lehman (2008-09-15); broad collapse."),
    ("euro_debt_crisis",    "2010-04-01", "2012-07-26", "financial_crisis", 2,
     "European sovereign-debt crisis - Greece-led default fears; risk-off bouts."),
    ("us_downgrade",        "2011-07-25", "2011-08-31", "financial_crisis", 2,
     "US debt-ceiling fight and S&P downgrade (AAA->AA+); sharp drop."),
    ("china_deval",         "2015-08-11", "2016-02-11", "financial_crisis", 2,
     "China yuan devaluation / equity crash; global sell-off."),
    ("us_china_trade",      "2018-03-22", "2019-12-13", "trade", 2,
     "US-China trade war - reciprocal tariffs; tech / supply-chain impact."),
    ("q4_2018_selloff",     "2018-10-01", "2018-12-24", "monetary", 2,
     "Q4-2018 sell-off on Fed-hike fears (S&P ~-20%)."),
    ("covid_crash",         "2020-02-20", "2020-04-07", "pandemic", 3,
     "COVID-19 shock - fastest crash on record; multiple circuit breakers."),
    ("covid_recovery",      "2020-04-08", "2021-12-31", "pandemic", 1,
     "Pandemic liquidity rally - massive stimulus / low rates; tech surge."),
    ("inflation_surge",     "2021-06-01", "2023-07-31", "inflation", 3,
     "40-year-high inflation - CPI peaked ~9% (2022-06)."),
    ("russia_ukraine",      "2022-02-24", "2026-06-06", "war", 3,
     "Russia-Ukraine war - energy / grain spikes; ongoing geopolitical risk."),
    ("fed_hikes_2022",      "2022-03-16", "2023-07-26", "monetary", 3,
     "Aggressive Fed hikes (0 -> 5.25-5.5%); bonds and growth stocks fell."),
    ("svb_crisis",          "2023-03-08", "2023-03-31", "financial_crisis", 2,
     "SVB / regional-bank crisis - bank-run fears; rate expectations whipsawed."),
    ("israel_hamas",        "2023-10-07", "2026-06-06", "war", 2,
     "Israel-Hamas war - Middle-East geopolitical risk; oil volatility."),
    ("tariff_turmoil_2025", "2025-04-02", "2025-05-31", "trade", 2,
     "2025 tariff shock - broad tariff announcements drove volatility."),
]


def event_list() -> List[dict]:
    """Returns the curated events as a list of dicts.

    Returns:
        One dict per event with ``name/start/end/type/severity/description`` keys.
    """
    return [{"name": n, "start": s, "end": e, "type": t, "severity": sev, "description": d}
            for n, s, e, t, sev, d in EVENTS]


def daily_rows(events: List[dict], start: str, end: str) -> List[dict]:
    """Expands events into one row per calendar day.

    On overlapping events, the highest-severity event fills the top-level fields; the
    full set of active events is recorded in ``all_active``.

    Args:
        events: Event dicts from :func:`event_list`.
        start: Inclusive start date (``YYYY-MM-DD``).
        end: Inclusive end date (``YYYY-MM-DD``).

    Returns:
        A list of daily ``event_context`` row dicts.
    """
    parsed = [(dt.date.fromisoformat(e["start"]), dt.date.fromisoformat(e["end"]), e) for e in events]
    day, last, one = dt.date.fromisoformat(start), dt.date.fromisoformat(end), dt.timedelta(days=1)
    rows = []
    while day <= last:
        active = [e for s, en, e in parsed if s <= day <= en]
        if active:
            top = max(active, key=lambda e: e["severity"])
            rows.append({"date": day.isoformat(), "event_active": 1,
                         "event_type": top["type"], "event_severity": top["severity"],
                         "event_name": top["name"], "event_desc": top["description"],
                         "all_active": "|".join(sorted(e["name"] for e in active))})
        else:
            rows.append({"date": day.isoformat(), "event_active": 0, "event_type": "none",
                         "event_severity": 0, "event_name": "", "event_desc": "", "all_active": ""})
        day += one
    return rows


def build(out_dir: "Path", start: str, end: str) -> None:
    """Writes the event list and its daily expansion.

    Args:
        out_dir: Directory to write ``event_calendar.json`` and
            ``event_context_daily.csv`` into.
        start: Inclusive start date (``YYYY-MM-DD``).
        end: Inclusive end date (``YYYY-MM-DD``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    events = event_list()
    with open(out_dir / "event_calendar.json", "w", encoding="utf-8") as f:
        json.dump(events, f, ensure_ascii=False, indent=2)
    print(f">> event_calendar.json: {len(events)} events")

    rows = daily_rows(events, start, end)
    with open(out_dir / "event_context_daily.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    active = sum(r["event_active"] for r in rows)
    print(f">> event_context_daily.csv: {len(rows)} days ({active} active, {active * 100 // len(rows)}%)")


def main() -> None:
    """Parses arguments and builds the event calendar."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2026-06-06")
    args = ap.parse_args()

    from mla.config import load_config, data_dir
    build(data_dir(load_config(args.config)) / "news", args.start, args.end)


if __name__ == "__main__":
    main()
