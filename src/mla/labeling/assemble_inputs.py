#!/usr/bin/env python3
"""Stage 4 — assemble the observable input blocks for each candidate.

For every candidate it attaches the blocks the agent reads:
    stock_features  : per-ticker technical indicators (from the panel)
    trend_context   : compressed medium-term trend features (all observable / past)
    macro_features  : macro / cross-asset features (from the panel)
    event_context   : curated market-event calendar (war / pandemic / crisis regimes)
    news_features   : the day's news summary — company + shared macro (from stage "news_summary")
    position_state  : the candidate's position (already on the candidate row)

The action is carried through fixed. Future fields (``_log``) are kept for analysis but are not
part of the model input.

Inputs:  ``signals/<T>/candidates.csv``, ``processed/panel_<T>.csv``,
         ``news/event_context_daily.csv``, ``news/news_features_<T>.json``,
         ``news/news_features_macro.json``
Output:  ``signals/<T>/candidates_full.jsonl``

Run:
    python -m mla.labeling.assemble_inputs                 # all config tickers
    python -m mla.labeling.assemble_inputs --tickers NVDA
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mla.config import load_config, data_dir, resolve_universe
from mla.labeling.news_summary import NO_NEWS

STOCK_COLS = ["close", "return_1d", "return_5d", "ma5_vs_ma20", "rsi_14",
              "macd", "macd_signal", "bollinger_position", "bollinger_pct",
              "volume_change", "volatility_20d", "atr_14"]
MACRO_COLS = ["gold_return_1d", "dxy_return_1d", "oil_return_1d",
              "sp500_return_1d", "nasdaq_return_1d", "ust_10y", "tbill_3m",
              "term_spread_10y3m", "vix_close", "vix_change_1d",
              "fed_funds", "cpi_yoy", "core_cpi_yoy", "market_regime"]
TREND_COLS = ["return_20d", "return_60d", "pct_from_20d_high", "pct_from_20d_low",
              "pct_from_52w_high", "close_vs_ma20", "close_vs_ma60", "ma20_slope",
              "max_drawdown_20d", "trend_streak", "vol_trend"]


def rnd(v, n: int = 2):
    """Rounds a numeric value to ``n`` places; passes through non-numerics; NaN/None -> None."""
    if v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return None if pd.isna(v) else round(float(v), n)
    return v


def compute_trend_context(panel: pd.DataFrame) -> pd.DataFrame:
    """Computes compressed medium-term trend features (all observable, all past).

    Args:
        panel: A per-ticker panel indexed by date (must include ``close``; ``ma20``/``ma60``/
            ``volatility_20d`` are used when present).

    Returns:
        A date-indexed DataFrame of trend features (see :data:`TREND_COLS`).
    """
    p = panel.sort_index()
    c = p["close"]
    out = pd.DataFrame(index=p.index)
    out["return_20d"] = c.pct_change(20) * 100
    out["return_60d"] = c.pct_change(60) * 100
    out["pct_from_20d_high"] = (c / c.rolling(20).max() - 1) * 100
    out["pct_from_20d_low"] = (c / c.rolling(20).min() - 1) * 100
    out["pct_from_52w_high"] = (c / c.rolling(252).max() - 1) * 100
    if "ma20" in p:
        out["close_vs_ma20"] = (c / p["ma20"] - 1) * 100
        slope = p["ma20"] - p["ma20"].shift(5)
        out["ma20_slope"] = slope.apply(lambda x: "rising" if x > 0 else ("falling" if x < 0 else "flat"))
    if "ma60" in p:
        out["close_vs_ma60"] = (c / p["ma60"] - 1) * 100
    out["max_drawdown_20d"] = ((c / c.rolling(20).max() - 1) * 100).rolling(20).min()
    # signed run length: +n = n up days in a row, -n = n down days
    streak, s = [], 0
    for v in c.diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0)):
        s = (s + v) if (v != 0 and (s == 0 or (s > 0) == (v > 0))) else (v if v != 0 else 0)
        streak.append(int(s))
    out["trend_streak"] = streak
    if "volatility_20d" in p:
        vt = p["volatility_20d"] - p["volatility_20d"].shift(20)
        out["vol_trend"] = vt.apply(lambda x: "rising" if x > 0 else ("falling" if x < 0 else "flat"))
    return out


def _load_features(path: Path) -> dict:
    """Loads a ``date -> news_features`` JSON cache (empty dict if missing)."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def classify_scenario(trend: dict, macro: dict) -> str:
    """Rule-based market scenario, priority top -> bottom (mirrors ``config.scenario``).

    Observable from current-day features (event_shock means *actual* market panic, not just a
    calendar event being active). It is stored on each sample for analysis / regime breakdown but
    is intentionally **not** part of the model input — see :func:`mla.labeling.build_sft.to_sft`.

    Args:
        trend: A ``trend_context`` block (uses ``return_20d``, ``ma20_slope``, ``max_drawdown_20d``).
        macro: A ``macro_features`` block (uses ``vix_close``, ``vix_change_1d``).

    Returns:
        One of ``event_shock`` | ``uptrend`` | ``downtrend`` | ``high_volatility`` | ``sideways``.
    """
    vix, dvix = macro.get("vix_close"), macro.get("vix_change_1d")
    mdd, r20, slope = trend.get("max_drawdown_20d"), trend.get("return_20d"), trend.get("ma20_slope")
    if (vix is not None and vix > 30) or (mdd is not None and mdd <= -20):
        return "event_shock"
    if r20 is not None and r20 > 5 and slope == "rising":
        return "uptrend"
    if r20 is not None and r20 < -5 and slope == "falling":
        return "downtrend"
    if (vix is not None and vix > 22) or (dvix is not None and dvix > 4):
        return "high_volatility"
    return "sideways"


def load_ticker_data(ticker: str, ddir: Path) -> dict:
    """Loads everything needed to assemble a ticker's observable inputs.

    Shared by candidate assembly (training data) and the backtest (every trading day), so the
    input the agent sees at inference is built exactly as in training.

    Args:
        ticker: Ticker symbol.
        ddir: Data directory.

    Returns:
        ``{panel, trend, ev, company, macro}`` (panel/ev date-indexed; company/macro are the
        ``date -> news_features`` caches).
    """
    panel = pd.read_csv(ddir / "processed" / f"panel_{ticker}.csv", parse_dates=["date"]).set_index("date")
    ev = pd.read_csv(ddir / "news" / "event_context_daily.csv")
    ev["date"] = pd.to_datetime(ev["date"])
    return {
        "panel": panel,
        "trend": compute_trend_context(panel),
        "ev": ev.set_index("date"),
        "company": _load_features(ddir / "news" / f"news_features_{ticker}.json"),
        "macro": _load_features(ddir / "news" / "news_features_macro.json"),
    }


def build_observable_input(ticker: str, date, data: dict, position_state: dict) -> dict:
    """Builds the agent's observable input (the 6 blocks) for one ``(ticker, date)``.

    Returns the same shape ``build_sft`` puts under ``input`` — so a backtest feeds the model the
    identical format it was trained on. Future/label info is intentionally absent.

    Args:
        ticker: Ticker symbol.
        date: A date (``YYYY-MM-DD`` string or Timestamp).
        data: The dict from :func:`load_ticker_data`.
        position_state: The current position block (from the candidate row or the live sim).

    Returns:
        ``{ticker, date, stock_features, trend_context, macro_features, event_context,
        news_features, position_state}``.
    """
    d = pd.Timestamp(date)
    ds = d.date().isoformat()
    panel, trend, ev = data["panel"], data["trend"], data["ev"]
    prow = panel.loc[d] if d in panel.index else None
    erow = ev.loc[d] if d in ev.index else None
    return {
        "ticker": ticker,
        "date": ds,
        "stock_features": ({c: rnd(prow[c]) for c in STOCK_COLS if c in prow.index}
                           if prow is not None else {}),
        "trend_context": ({c: rnd(trend.loc[d][c]) for c in TREND_COLS
                           if d in trend.index and c in trend.columns}),
        "macro_features": ({c: rnd(prow[c]) for c in MACRO_COLS if c in prow.index}
                           if prow is not None else {}),
        "event_context": ({
            "event_active": int(erow["event_active"]),
            "event_type": erow["event_type"],
            "event_severity": int(erow["event_severity"]),
            "event_name": erow["event_name"] if pd.notna(erow["event_name"]) else "",
            "event_desc": erow["event_desc"] if pd.notna(erow["event_desc"]) else "",
        } if erow is not None else {"event_active": 0, "event_type": "none"}),
        "news_features": {"company": data["company"].get(ds, dict(NO_NEWS)),
                          "macro": data["macro"].get(ds, dict(NO_NEWS))},
        "position_state": position_state,
    }


def assemble_ticker(ticker: str, ddir: Path) -> int:
    """Assembles the full input for one ticker and writes ``candidates_full.jsonl``.

    Args:
        ticker: Ticker symbol.
        ddir: Data directory.

    Returns:
        The number of candidates written.
    """
    cand = pd.read_csv(ddir / "signals" / ticker / "candidates.csv", parse_dates=["date"])
    data = load_ticker_data(ticker, ddir)
    out_path = ddir / "signals" / ticker / "candidates_full.jsonl"
    n_news = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for _, r in cand.iterrows():
            ds = r["date"].date().isoformat()
            pos = {"current_position": r["current_position"], "entry_price": rnd(r["entry_price"]),
                   "unrealized_return": rnd(r["unrealized_return"]), "holding_period": int(r["holding_period"])}
            inp = build_observable_input(ticker, ds, data, pos)
            if ds in data["company"] or ds in data["macro"]:
                n_news += 1
            sample = {**inp,
                      "action": r["action"],                 # fixed label
                      # observable regime; stored for analysis, NOT fed to the model (see build_sft).
                      "scenario": classify_scenario(inp["trend_context"], inp["macro_features"]),
                      "_log": {"trigger": r.get("triggers", ""),
                               "fwd_ret": rnd(r.get("fwd_ret_log")),
                               "barrier": r.get("barrier_hit_log"),
                               "zone": r.get("zone_id_log")}}
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    pct = n_news * 100 // len(cand) if len(cand) else 0
    print(f">> {ticker}: {len(cand)} assembled ({n_news} with news, {pct}%) -> {out_path}")
    return len(cand)


def main() -> None:
    """Assembles inputs for each ticker in the universe."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.universe")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    for t in args.tickers or resolve_universe(cfg):
        if not (ddir / "signals" / t / "candidates.csv").exists():
            print(f"   [skip] {t}: signals/{t}/candidates.csv not found (run candidates first)")
            continue
        assemble_ticker(t, ddir)


if __name__ == "__main__":
    main()
