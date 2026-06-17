#!/usr/bin/env python3
"""Stage 3 — turn signals into labeled decision-point candidates.

Three steps:
    1. Zone dedup: keep only the first signal of each zone as its representative.
    2. Hard-contradiction rules: drop signals that plainly contradict the observable context
       (e.g. buying at an extreme overbought RSI). These are treated as "never happened",
       not soft-scored.
    3. Position state machine: walk every trading day, executing only valid transitions
       (cash -> Open Long, long -> Sell). On the remaining days, sample Hold Cash / Hold Long
       candidates evenly over time and compute the position state.

Future fields (``fwd_ret``/``barrier``) are carried with a ``_log`` suffix so they are visible
for analysis but never enter the model input.

Inputs:  ``signals/<T>/signals.csv``, ``processed/panel_<T>.csv``
Output:  ``signals/<T>/candidates.csv``

Run:
    python -m mla.labeling.candidates                 # all config tickers
    python -m mla.labeling.candidates --tickers NVDA
"""

import argparse
from pathlib import Path
from collections import Counter
from typing import List, Optional

import numpy as np
import pandas as pd

from mla.config import load_config, data_dir, resolve_universe


def buy_hard_drop(r: pd.Series) -> Optional[str]:
    """Returns a reason string if a buy signal plainly contradicts context, else ``None``."""
    if r["rsi_14"] > 82:                                              # buying at extreme overbought
        return "rsi>82"
    if r["market_regime"] == "risk_off" and r["vix_change_1d"] > 3:   # buying into a panic
        return "riskoff+vix_spike"
    if r["return_5d"] > 20:                                           # chasing an already-spiked move
        return "return5d>20"
    return None


def sell_hard_drop(r: pd.Series) -> Optional[str]:
    """Returns a reason string if a sell signal plainly contradicts context, else ``None``."""
    if (r["market_regime"] == "risk_on" and r["macd_signal"] == "bullish"
            and r["ma5_vs_ma20"] == "above" and r["return_5d"] > 5):  # selling mid strong uptrend
        return "strong_uptrend"
    return None


def _mk(row: pd.Series, action: str, rep, cur_pos: str,
        entry, unreal, hold: int) -> dict:
    """Builds one candidate row: observable features + position state + log-only future info."""
    g = lambda k: (None if pd.isna(row.get(k)) else row.get(k))
    return {
        "date": row["date"].date().isoformat(),
        "action": action,
        "current_position": cur_pos,
        "entry_price": None if entry is None else round(float(entry), 2),
        "unrealized_return": None if unreal is None else round(float(unreal) * 100, 2),
        "holding_period": int(hold),
        "triggers": "" if rep is None else rep["triggers"],
        "close": round(float(row["close"]), 2),
        "rsi_14": g("rsi_14"),
        "macd_signal": g("macd_signal"),
        "ma5_vs_ma20": g("ma5_vs_ma20"),
        "bollinger_position": g("bollinger_position"),
        "return_5d": g("return_5d"),
        "market_regime": g("market_regime"),
        "vix_change_1d": g("vix_change_1d"),
        # log-only (future info; never a model input)
        "fwd_ret_log": None if rep is None else rep["fwd_ret"],
        "barrier_hit_log": None if rep is None else rep["barrier_hit"],
        "zone_id_log": None if rep is None else rep["zone_id"],
    }


def build_candidates(ticker: str, ddir: Path, cfg) -> pd.DataFrame:
    """Builds the candidate set for one ticker (dedup + hard rules + state machine).

    Args:
        ticker: Ticker symbol.
        ddir: Data directory.
        cfg: Loaded configuration.

    Returns:
        A DataFrame of candidate rows (one per decision point), sorted by date.
    """
    act = cfg.action
    entry, exit_ = act["entry"], act["exit"]            # "Open Long", "Sell"
    hold_cash, hold_long = "Hold Cash", "Hold Long"
    hold_per_side = cfg.candidates["hold_per_side"]

    sig = pd.read_csv(ddir / "signals" / ticker / "signals.csv", parse_dates=["date"])
    panel = pd.read_csv(ddir / "processed" / f"panel_{ticker}.csv", parse_dates=["date"])
    panel = panel[panel["date"] >= sig["date"].min()].reset_index(drop=True)

    # (1) zone dedup: first signal per zone
    reps = sig.sort_values("date").groupby("zone_id", as_index=False).first()
    reps = reps.sort_values("date").reset_index(drop=True)
    # merge macro columns the hard rules need (not present in signals)
    reps = reps.merge(panel[["date", "market_regime", "vix_change_1d"]], on="date", how="left")

    # (2) hard-contradiction filter
    surv_buy, surv_sell, dropped = {}, {}, []
    for _, r in reps.iterrows():
        if r["signal"] == "buy":
            why = buy_hard_drop(r)
            dropped.append((r["date"], "buy", why)) if why else surv_buy.__setitem__(r["date"], r)
        else:
            why = sell_hard_drop(r)
            dropped.append((r["date"], "sell", why)) if why else surv_sell.__setitem__(r["date"], r)

    # (3) state-machine walk over every trading day
    pos, entry_price, entry_idx = "cash", None, None
    emitted, hold_long_cand, hold_cash_cand = [], [], []
    pser = panel.reset_index(drop=True)
    for i, row in pser.iterrows():
        d, c = row["date"], float(row["close"])
        if pos == "cash":
            if d in surv_buy:
                emitted.append(_mk(row, entry, surv_buy[d], pos, None, None, 0))
                pos, entry_price, entry_idx = "long", c, i
            else:
                hold_cash_cand.append(i)
        else:                                            # long
            if d in surv_sell:
                emitted.append(_mk(row, exit_, surv_sell[d], pos, entry_price,
                                   (c - entry_price) / entry_price, i - entry_idx))
                pos, entry_price, entry_idx = "cash", None, None
            else:
                hold_long_cand.append((i, entry_price, entry_idx))

    # evenly-spaced, deterministic Hold sampling
    def pick(items, n):
        if len(items) <= n:
            return items
        sel = np.linspace(0, len(items) - 1, n).round().astype(int)
        return [items[k] for k in sorted(set(sel))]

    for i in pick(hold_cash_cand, hold_per_side):
        emitted.append(_mk(pser.iloc[i], hold_cash, None, "cash", None, None, 0))
    for (i, ep, ei) in pick(hold_long_cand, hold_per_side):
        row = pser.iloc[i]
        emitted.append(_mk(row, hold_long, None, "long", ep, (float(row["close"]) - ep) / ep, i - ei))

    out = pd.DataFrame(emitted).sort_values("date").reset_index(drop=True)
    vc = dict(sorted(out["action"].value_counts().to_dict().items()))
    print(f">> {ticker}: {len(out)} candidates {vc}")
    print(f"   dedup reps {len(reps)} -> hard-dropped {len(dropped)} "
          f"{dict(Counter(w for _, _, w in dropped)) if dropped else ''}")
    return out


def main() -> None:
    """Builds candidates for each ticker in the universe."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.universe")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    for t in args.tickers or resolve_universe(cfg):
        sig_path = ddir / "signals" / t / "signals.csv"
        if not sig_path.exists():
            print(f"   [skip] {t}: {sig_path} not found (run signal_zones first)")
            continue
        out = build_candidates(t, ddir, cfg)
        path = ddir / "signals" / t / "candidates.csv"
        out.to_csv(path, index=False)
        print(f"   -> {path}")


if __name__ == "__main__":
    main()
