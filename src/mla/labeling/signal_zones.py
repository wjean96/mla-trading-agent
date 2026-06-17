#!/usr/bin/env python3
"""Stage 2 - hybrid signal labeling (volatility-adaptive, multi-ticker).

A point is labeled a buy/sell signal only if BOTH hold:

  1. Technical trigger (observable that day):
       buy:  golden cross | MACD up-cross | RSI oversold rebound | Bollinger lower
       sell: death cross  | MACD down-cross | RSI overbought      | Bollinger upper
  2. Triple-barrier confirmation: from the trigger close, look forward ``horizon`` days;
     whichever of the upper / lower / time barrier is hit first decides the direction.
     A buy is kept iff the upper barrier is hit first; a sell iff the lower barrier is.

Barriers are **volatility-adaptive** so one setting fits every ticker::

    sigma_H        = volatility_20d (daily %) * sqrt(horizon)   # per ticker and day
    upper_barrier% = barrier_up_k * sigma_H
    lower_barrier% = barrier_dn_k * sigma_H

The future (barrier) result is used only to *select* which points to label; it is logged
but never used as a model input.

Outputs (under ``<data_dir>/signals/<TICKER>/``):
    signals.csv: one row per labeled signal.
    zones.csv: adjacent signals merged into zones.

Run:
    python -m mla.labeling.signal_zones                  # all config tickers
    python -m mla.labeling.signal_zones --tickers NVDA
"""

import argparse
from math import sqrt
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from mla.config import load_config, data_dir, resolve_universe

# Columns that must be present and non-null to evaluate a signal.
REQUIRED = ["close", "rsi_14", "macd_hist", "bollinger_pct", "volatility_20d"]


def barrier_first_touch(close: np.ndarray, i: int, horizon: int,
                        up_pct: float, dn_pct: float) -> Tuple[str, int, float]:
    """Finds which triple barrier is hit first from index ``i``.

    Args:
        close: Array of close prices.
        i: Index of the trigger day.
        horizon: Number of forward days to scan.
        up_pct: Upper barrier as a percentage move (e.g. ``8.0`` for +8%).
        dn_pct: Lower barrier as a percentage move (e.g. ``6.0`` for -6%).

    Returns:
        A ``(barrier, days, ret)`` tuple where ``barrier`` is ``"up"``, ``"dn"`` or
        ``"none"`` (time barrier), ``days`` is days to the touch, and ``ret`` is the
        realized fractional return at that point.
    """
    base, n = close[i], len(close)
    for k in range(1, horizon + 1):
        j = i + k
        if j >= n:
            break
        r = close[j] / base - 1.0
        if r >= up_pct / 100.0:
            return "up", k, r
        if r <= -dn_pct / 100.0:
            return "dn", k, r
    j = min(i + horizon, n - 1)
    return "none", j - i, close[j] / base - 1.0


def _triggers(df: pd.DataFrame, p: dict) -> Dict[str, pd.Series]:
    """Computes the boolean technical-trigger series for a panel.

    Args:
        df: Per-ticker panel (already filtered and cleaned).
        p: Labeling parameters (``rsi_oversold/overbought``, ``bollinger_low/high``).

    Returns:
        A dict of named boolean Series for each individual trigger.
    """
    rsi, bb, mh = df["rsi_14"], df["bollinger_pct"], df["macd_hist"]
    above = df["ma5_vs_ma20"] == "above"
    return {
        "golden_cross": above & (~above.shift(1, fill_value=False)),
        "death_cross": (~above) & (above.shift(1, fill_value=False)),
        "macd_bull_cross": (mh > 0) & (mh.shift(1) <= 0),
        "macd_bear_cross": (mh < 0) & (mh.shift(1) >= 0),
        "rsi_oversold_rebound": (rsi.shift(1) < p["rsi_oversold"]) & (rsi > rsi.shift(1)),
        "rsi_overbought": rsi > p["rsi_overbought"],
        "bollinger_lower": bb < p["bollinger_low"],
        "bollinger_upper": bb > p["bollinger_high"],
    }


BUY_TRIGGERS = ["golden_cross", "macd_bull_cross", "rsi_oversold_rebound", "bollinger_lower"]
SELL_TRIGGERS = ["death_cross", "macd_bear_cross", "rsi_overbought", "bollinger_upper"]


def _row(df: pd.DataFrame, i: int, signal: str, names: List[str],
         tb: str, k: int, r: float, up_pct: float, dn_pct: float) -> dict:
    """Builds one signal row. Future fields (``fwd_ret``/``barrier_hit``) are log-only."""
    d = df.iloc[i]
    return {
        "date": d["date"].date().isoformat(),
        "signal": signal,
        "close": round(float(d["close"]), 2),
        "triggers": "|".join(names),
        "barrier_hit": tb,
        "days_to_barrier": k,
        "fwd_ret": round(float(r) * 100, 2),
        "barrier_up_pct": round(up_pct, 2),
        "barrier_dn_pct": round(dn_pct, 2),
        "rsi_14": round(float(d["rsi_14"]), 1),
        "macd_signal": d.get("macd_signal", ""),
        "ma5_vs_ma20": d.get("ma5_vs_ma20", ""),
        "bollinger_position": d.get("bollinger_position", ""),
        "bollinger_pct": round(float(d["bollinger_pct"]), 2),
        "return_5d": round(float(d.get("return_5d", np.nan)), 2),
        "volatility_20d": round(float(d["volatility_20d"]), 2),
    }


def assign_zones(sig: pd.DataFrame, gap: int) -> List[str]:
    """Groups same-signal rows within ``gap`` trading days into a shared zone id.

    Args:
        sig: Signal rows sorted by date.
        gap: Maximum spacing (in trading days, approximated via calendar days) for two
            signals of the same side to belong to the same zone.

    Returns:
        A list of zone ids aligned to ``sig`` rows (e.g. ``"B003"``, ``"S012"``).
    """
    zone_ids, counters, last = [], {"buy": 0, "sell": 0}, {"buy": None, "sell": None}
    dates = pd.to_datetime(sig["date"])
    for idx in range(len(sig)):
        s = sig.iloc[idx]["signal"]
        d = dates.iloc[idx]
        if last[s] is None or (d - last[s]).days > gap * 2:
            counters[s] += 1
        zone_ids.append(f"{s[0].upper()}{counters[s]:03d}")
        last[s] = d
    return zone_ids


def label_ticker(ticker: str, ddir: Path, start: str, end: str, p: dict) -> None:
    """Labels signals for a single ticker and writes the signal and zone files.

    Args:
        ticker: Ticker symbol (expects ``processed/panel_<ticker>.csv``).
        ddir: Data directory.
        start: Inclusive start date (``YYYY-MM-DD``).
        end: Inclusive end date (``YYYY-MM-DD``).
        p: Labeling parameters from the config.
    """
    panel = ddir / "processed" / f"panel_{ticker}.csv"
    if not panel.exists():
        print(f"   [skip] {ticker}: {panel} not found")
        return
    df = pd.read_csv(panel, parse_dates=["date"])
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    df = df.dropna(subset=REQUIRED).reset_index(drop=True)
    if df.empty:
        print(f"   [skip] {ticker}: no usable rows")
        return

    trig = _triggers(df, p)
    buy_any = np.logical_or.reduce([trig[t].to_numpy() for t in BUY_TRIGGERS])
    sell_any = np.logical_or.reduce([trig[t].to_numpy() for t in SELL_TRIGGERS])
    close = df["close"].to_numpy()
    # volatility-adaptive barriers: sigma over the horizon, per day
    sigma_h = df["volatility_20d"].to_numpy() * sqrt(p["horizon"])
    up_pcts = p["barrier_up_k"] * sigma_h
    dn_pcts = p["barrier_dn_k"] * sigma_h

    rows = []
    for i in range(len(df)):
        up_pct, dn_pct = float(up_pcts[i]), float(dn_pcts[i])
        if buy_any[i]:
            tb, k, r = barrier_first_touch(close, i, p["horizon"], up_pct, dn_pct)
            if tb == "up":
                names = [t for t in BUY_TRIGGERS if trig[t].iloc[i]]
                rows.append(_row(df, i, "buy", names, tb, k, r, up_pct, dn_pct))
        if sell_any[i]:
            tb, k, r = barrier_first_touch(close, i, p["horizon"], up_pct, dn_pct)
            if tb == "dn":
                names = [t for t in SELL_TRIGGERS if trig[t].iloc[i]]
                rows.append(_row(df, i, "sell", names, tb, k, r, up_pct, dn_pct))

    out = ddir / "signals" / ticker            # per-ticker labeling folder
    out.mkdir(parents=True, exist_ok=True)
    if not rows:
        print(f"   {ticker}: 0 signals")
        return
    sig = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    sig["zone_id"] = assign_zones(sig, p["zone_gap"])
    sig.to_csv(out / "signals.csv", index=False)

    zones = (sig.groupby(["signal", "zone_id"])
             .agg(start=("date", "min"), end=("date", "max"), n_days=("date", "size"),
                  avg_fwd_ret=("fwd_ret", "mean"))
             .reset_index().sort_values("start"))
    zones.to_csv(out / "zones.csv", index=False)

    nb, ns = int((sig.signal == "buy").sum()), int((sig.signal == "sell").sum())
    print(f"   {ticker}: {len(sig)} signals (buy {nb} / sell {ns}), "
          f"{sig.zone_id.nunique()} zones | "
          f"buy fwd {sig[sig.signal=='buy'].fwd_ret.mean():+.1f}% / "
          f"sell {sig[sig.signal=='sell'].fwd_ret.mean():+.1f}%")


def main() -> None:
    """Parses arguments, loads config, and labels each ticker in the universe."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.tickers")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tickers = args.tickers or resolve_universe(cfg)
    ddir = data_dir(cfg)
    params = dict(cfg.labeling)
    print(f">> labeling {list(tickers)} "
          f"(H={params['horizon']}, up_k={params['barrier_up_k']}, dn_k={params['barrier_dn_k']})")
    for t in tickers:
        label_ticker(t, ddir, cfg.project.start, cfg.project.end, params)


if __name__ == "__main__":
    main()
