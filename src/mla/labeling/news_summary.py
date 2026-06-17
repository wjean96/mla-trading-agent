#!/usr/bin/env python3
"""Summarize each day's news into a ``news_features`` record with an LLM.

The news summary is an **objective per-day feature**: it states what happened and why it could
push the price up or down (the news part of a buy/sell rationale) — it does not decide the
action, which the agent judges from news + trend + position together. By default every day that
has news is summarized; days without news need no call (the consumer uses the no-news default).

Two **separate** summaries are produced, mirroring the shared/per-ticker split used in data
collection:

    macro news   -> shared, summarized ONCE for the whole universe
                    <data_dir>/news/news_features_macro.json   (date -> news_features)
    company news -> per ticker
                    <data_dir>/news/news_features_<TICKER>.json (date -> news_features)

Macro news is the same file for every ticker, so summarizing it once (not once per ticker)
avoids redundant work — the saving grows with the universe size. Input assembly later combines
the company summary (ticker-specific) with the shared macro summary for each day.

Each record:

    {daily_news_summary (English), sentiment, event_type, expected_impact, importance}

It is **one LLM call per day** (not per article), the per-day article count is capped, and
results are **cached by date** so re-runs do not redo work. Backend (OpenAI / local vLLM) is
set by ``cfg.llm`` (local vLLM has no per-call cost).

Run:
    export OPENAI_API_KEY=...                            # only for backend: openai
    python -m mla.labeling.news_summary                 # macro (once) + all config tickers
    python -m mla.labeling.news_summary --tickers NVDA  # macro (once) + NVDA
    python -m mla.labeling.news_summary --skip-macro    # company only (macro already done)
"""

import json
import argparse
import datetime as dt
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

from mla.config import load_config, data_dir, resolve_universe
from mla.llm import get_client, complete_json

SCHEMA = {
    "type": "object",
    "properties": {
        "daily_news_summary": {"type": "string"},
        "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative", "mixed"]},
        "event_type": {"type": "string", "enum": [
            "earnings", "macro", "product", "regulation", "analyst_report",
            "legal", "supply_chain", "management", "geopolitical", "none"]},
        "expected_impact": {"type": "string", "enum": ["upward", "neutral", "downward", "mixed"]},
        "importance": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["daily_news_summary", "sentiment", "event_type", "expected_impact", "importance"],
    "additionalProperties": False,
}

COMPANY_SYSTEM = (
    "You summarize a day's news about a SPECIFIC COMPANY for a trading agent. You are given "
    "article summaries extracted from the article bodies, so judge by content and ignore any "
    "sensational/clickbait phrasing. In 'daily_news_summary' (English), state concisely WHAT "
    "happened and, crucially, WHY it could push the stock up or down — the directional basis a "
    "trader would weigh (e.g. demand, pricing/margins, competition, guidance, regulation). This "
    "is the news part of a buy/sell rationale, not the final decision (price trend and position "
    "are judged separately). Then fill the structured tags consistently with that reasoning. "
    "Output JSON only."
)

MACRO_SYSTEM = (
    "You summarize a day's MARKET-WIDE / MACRO news (interest rates, inflation, the Fed, "
    "geopolitics, broad market moves) for a trading agent. You are given article summaries "
    "extracted from the article bodies, so judge by content and ignore any sensational/clickbait "
    "phrasing. In 'daily_news_summary' (English), state concisely WHAT happened in the macro "
    "backdrop and WHY it is risk-on or risk-off for equities broadly — the directional basis a "
    "trader would weigh. This is the news part of a buy/sell rationale, not the final decision. "
    "Then fill the structured tags consistently with that reasoning. Output JSON only."
)

NO_NEWS = {"daily_news_summary": "No major news.", "sentiment": "neutral",
           "event_type": "none", "expected_impact": "neutral", "importance": "low"}


def _index_files(ddir: Path, sources: List[str]) -> Dict[str, List[dict]]:
    """Indexes the given ``.jsonl`` news files by date, keeping body-based summaries.

    Args:
        ddir: Data directory.
        sources: ``news/raw`` file stems to read (without the ``.jsonl`` suffix).

    Returns:
        A ``date -> [{title, summary}, ...]`` mapping (titles de-duplicated per day).
    """
    idx: Dict[str, List[dict]] = defaultdict(list)
    seen: Dict[str, set] = defaultdict(set)
    raw = ddir / "news" / "raw"
    for src in sources:
        fp = raw / f"{src}.jsonl"
        if not fp.exists():
            continue
        for line in open(fp, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            d = (r.get("date") or "")[:10]
            title = (r.get("title") or "").strip()
            if not d or not title or title in seen[d]:
                continue
            seen[d].add(title)
            idx[d].append({"title": title, "summary": (r.get("summary") or "").strip()})
    return idx


def build_company_index(ddir: Path, ticker: str) -> Dict[str, List[dict]]:
    """Indexes a single ticker's company news (FNSPID + Finnhub + AlphaVantage)."""
    return _index_files(ddir, [f"company_{ticker}", f"finnhub_{ticker}", f"alphavantage_{ticker}"])


def build_macro_index(ddir: Path) -> Dict[str, List[dict]]:
    """Indexes the shared macro news (one file, the same for every ticker)."""
    return _index_files(ddir, ["macro_news"])


def gather(idx: Dict[str, List[dict]], date: str, window_days: int, cap: int) -> List[dict]:
    """Collects up to ``cap`` articles for ``date`` and the prior ``window_days`` days.

    Args:
        idx: A news index from :func:`build_company_index` / :func:`build_macro_index`.
        date: Target date (``YYYY-MM-DD``).
        window_days: Number of prior calendar days to include.
        cap: Maximum number of articles to return.

    Returns:
        A list of ``{title, summary}`` dicts (at most ``cap``).
    """
    d0 = dt.date.fromisoformat(date)
    arts: List[dict] = []
    for k in range(window_days + 1):
        arts += idx.get((d0 - dt.timedelta(days=k)).isoformat(), [])
    return arts[:cap]


def summarize_day(client, model: str, system: str, articles: List[dict]) -> dict:
    """Summarizes one day's articles into a ``news_features`` record.

    Args:
        client: LLM client.
        model: Model name.
        system: System prompt (company or macro).
        articles: ``{title, summary}`` dicts for the day (already capped).

    Returns:
        A ``news_features`` dict (the no-news default if ``articles`` is empty — no API call).
    """
    if not articles:
        return dict(NO_NEWS)
    user = "Articles (title + body summary):\n" + json.dumps(articles, ensure_ascii=False)
    return complete_json(client, model, system, user, SCHEMA)


def _summarize_dates(idx: Dict[str, List[dict]], dates: List[str], cache_path: Path,
                     system: str, client, model: str, ns: dict, desc: str) -> dict:
    """Summarizes ``dates`` against an index, using and updating the on-disk cache.

    Args:
        idx: News index to draw articles from.
        dates: Dates (``YYYY-MM-DD``) to summarize.
        cache_path: JSON cache file (``date -> news_features``).
        system: System prompt (company or macro).
        client: LLM client.
        model: Model name.
        ns: ``news_summary`` config (``window_days``, ``max_articles_per_day``).
        desc: tqdm progress label.

    Returns:
        The full ``date -> news_features`` cache.
    """
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [d for d in dict.fromkeys(dates) if d not in cache]
    workers = int(ns.get("workers", 1))
    print(f">> {desc}: {len(set(dates))} dates, {len(cache)} cached, {len(todo)} to summarize "
          f"({workers} workers)")

    def _one(d):
        return d, summarize_day(client, model, system,
                                gather(idx, d, ns["window_days"], ns["max_articles_per_day"]))

    def _save():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    # Concurrent requests let the vLLM server batch them (max_num_seqs); the OpenAI client is
    # thread-safe. workers=1 falls back to sequential.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, (d, feat) in enumerate(tqdm(
                ex.map(_one, todo), total=len(todo), desc=desc, unit="day")):
            cache[d] = feat
            if (i + 1) % 100 == 0:            # periodic save (resume safety)
                _save()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"   -> {cache_path}")
    return cache


def _window_dates(idx: Dict[str, List[dict]], cfg) -> List[str]:
    """Returns the index's dates restricted to the project window ``[start, end]``."""
    s, e = cfg.project["start"][:10], cfg.project["end"][:10]
    return sorted(d for d in idx if s <= d <= e)


def run_macro(dates: List[str] | None, ddir: Path, cfg) -> dict:
    """Summarizes the shared macro news (once for the whole universe).

    Args:
        dates: Dates to summarize. If ``None`` (default), every day that has macro news.
        ddir: Data directory.
        cfg: Loaded configuration.

    Returns:
        The ``date -> news_features`` macro cache.
    """
    idx = build_macro_index(ddir)
    if dates is None:                              # default: macro-news days in the project window
        dates = _window_dates(idx, cfg)
    client, model = get_client(cfg)
    return _summarize_dates(
        idx, dates, ddir / "news" / "news_features_macro.json",
        MACRO_SYSTEM, client, model, dict(cfg.news_summary), desc="news:macro")


def run_company(ticker: str, ddir: Path, cfg, dates: List[str] | None = None) -> dict:
    """Summarizes one ticker's company news.

    Args:
        ticker: Ticker symbol.
        ddir: Data directory.
        cfg: Loaded configuration.
        dates: Dates to summarize. If ``None`` (default), every day that has company news.

    Returns:
        The ``date -> news_features`` company cache for the ticker.
    """
    idx = build_company_index(ddir, ticker)
    if dates is None:                              # default: company-news days in the project window
        dates = _window_dates(idx, cfg)
    client, model = get_client(cfg)
    return _summarize_dates(
        idx, dates, ddir / "news" / f"news_features_{ticker}.json",
        COMPANY_SYSTEM, client, model, dict(cfg.news_summary), desc=f"news:{ticker}")


def _dates_from_csv(path: Path) -> List[str] | None:
    """Reads override dates from a CSV with a ``date`` column (``None`` if missing)."""
    if not path.exists():
        print(f"   [skip] {path} not found")
        return None
    return sorted({str(d)[:10] for d in pd.read_csv(path)["date"]})


def main() -> None:
    """Parses arguments, summarizes shared macro once, then company news per ticker.

    By default every day that has news is summarized (no signals needed). Days without news need
    no summary — the consumer uses the no-news default. Pass ``--dates-from <csv>`` to restrict
    to specific dates instead.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.universe")
    ap.add_argument("--dates-from", help="optional CSV with a 'date' column to restrict dates "
                    "(default: all days that have news)")
    ap.add_argument("--skip-macro", action="store_true", help="company only (macro already done)")
    ap.add_argument("--skip-company", action="store_true", help="shared macro only")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    backend = cfg.llm.backend            # build the client lazily (run_*), so --skip-* needs no key
    model = cfg.llm.openai_model if backend == "openai" else cfg.llm.vllm_model
    print(f"== news summarization (backend={backend}, model={model}) ==")

    override = _dates_from_csv(Path(args.dates_from)) if args.dates_from else None

    if not args.skip_macro:
        run_macro(override, ddir, cfg)             # shared, once for the whole universe

    if not args.skip_company:
        for t in args.tickers or resolve_universe(cfg):
            run_company(t, ddir, cfg, dates=override)


if __name__ == "__main__":
    main()
