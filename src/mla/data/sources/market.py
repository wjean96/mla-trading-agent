#!/usr/bin/env python3
"""Stage 1 (common) - shared market & macro collection, in one step.

Collects every cross-asset and macro series that is **shared across all tickers** and
builds the daily macro feature frame. Run this once; :mod:`mla.data.sources.stock` merges its
output (``macro_daily.csv``) into each per-ticker panel.

The asset/macro universe is declared in ``configs/default.yaml`` under ``market`` (price
assets, treasury yields, VIX, FRED series), so it can be extended without code changes.

Outputs (under ``<data_dir>``):
    raw/market_<name>.csv, raw/rate_<name>.csv, raw/fred_<name>.csv: raw series.
    processed/macro_daily.csv: macro + cross-asset features aligned to trading days.

Run:
    python -m mla.data.sources.market
    python -m mla.data.sources.market --start 2000-01-01
"""

import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from tqdm import tqdm

from mla.config import load_config, data_dir
from mla.data.sources.fetch import fetch_yf, fetch_fred


def build_macro_frame(price_close: Dict[str, pd.Series],
                      rate_close: Dict[str, pd.Series],
                      vix_close: Optional[pd.Series],
                      fred_series: Dict[str, pd.Series],
                      term_spread: Optional[List[str]] = None) -> pd.DataFrame:
    """Builds the daily macro / cross-asset feature frame.

    Derived features are guarded by key presence, so removing assets from the config does
    not break the build.

    Args:
        price_close: Map of name -> close series for price-type assets.
        rate_close: Map of name -> level series for treasury-yield assets.
        vix_close: VIX close series, or ``None``.
        fred_series: Map of name -> monthly FRED series.
        term_spread: Optional ``[long_name, short_name]`` to compute a yield spread.

    Returns:
        A daily-indexed DataFrame of macro features, including a ``market_regime`` label
        when NASDAQ returns are available.
    """
    macro = pd.DataFrame()
    for name, s in price_close.items():
        macro[f"{name}_close"] = s
        macro[f"{name}_return_1d"] = s.pct_change() * 100
    for name, s in rate_close.items():
        macro[name] = s
        macro[f"{name}_chg_1d"] = s.diff()
    if term_spread and set(term_spread).issubset(rate_close):
        long_, short_ = term_spread
        macro[f"term_spread_{long_}_{short_}"] = rate_close[long_] - rate_close[short_]
    if vix_close is not None:
        macro["vix_close"] = vix_close
        macro["vix_change_1d"] = vix_close.diff()

    cal = pd.DataFrame()
    for name, s in fred_series.items():
        cal = s.to_frame() if cal.empty else cal.join(s, how="outer")
    if "cpi" in fred_series:
        cal["cpi_yoy"] = fred_series["cpi"].pct_change(12) * 100
        cal["cpi_mom"] = fred_series["cpi"].pct_change(1) * 100
    if "core_cpi" in fred_series:
        cal["core_cpi_yoy"] = fred_series["core_cpi"].pct_change(12) * 100
    if len(macro) and len(cal):
        cal_daily = cal.reindex(macro.index.union(cal.index)).sort_index().ffill()
        macro = macro.join(cal_daily.reindex(macro.index), how="left")

    if "nasdaq_return_1d" in macro.columns:
        nas = macro["nasdaq_return_1d"]
        vix = macro.get("vix_change_1d", pd.Series(0, index=macro.index))
        macro["market_regime"] = np.where(
            (nas > 0) & (vix <= 0), "risk_on",
            np.where((nas < 0) & (vix > 0), "risk_off", "neutral"))
    macro.index.name = "date"
    return macro


def collect_market(market_cfg: dict, start: str, ddir: Path) -> pd.DataFrame:
    """Downloads the shared universe and writes ``macro_daily.csv``.

    Args:
        market_cfg: The ``market`` config section (price/rate/vix/fred/term_spread).
        start: Collection start date as ``YYYY-MM-DD``.
        ddir: Data directory; ``raw/`` and ``processed/`` are created under it.

    Returns:
        The daily macro feature frame (also written to ``processed/macro_daily.csv``).
    """
    raw, proc = ddir / "raw", ddir / "processed"
    raw.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)

    # yfinance assets (price + rate + VIX) under one progress bar
    yf_tasks = [("price", n, s) for n, s in dict(market_cfg.get("price_assets", {})).items()]
    yf_tasks += [("rate", n, s) for n, s in dict(market_cfg.get("rate_assets", {})).items()]
    if market_cfg.get("vix"):
        yf_tasks.append(("vix", "vix", market_cfg["vix"]))
    price_close, rate_close, vix_close = {}, {}, None
    for kind, name, sym in tqdm(yf_tasks, desc="market (yfinance)", unit="asset"):
        df = fetch_yf(sym, start)
        if df is None:
            continue
        if kind == "price":
            df.to_csv(raw / f"market_{name}.csv")
            price_close[name] = df["Close"].rename(name)
        elif kind == "rate":
            df.to_csv(raw / f"rate_{name}.csv")
            rate_close[name] = df["Close"].rename(name)
        else:
            df.to_csv(raw / "market_vix.csv")
            vix_close = df["Close"].rename("vix")

    fred_series = {}
    for name, sid in tqdm(dict(market_cfg.get("fred", {})).items(), desc="macro (FRED)", unit="series"):
        df = fetch_fred(sid, start)
        if df is not None:
            df.to_csv(raw / f"fred_{name}.csv")
            fred_series[name] = df[sid].rename(name)

    macro = build_macro_frame(price_close, rate_close, vix_close, fred_series,
                              market_cfg.get("term_spread"))
    macro.to_csv(proc / "macro_daily.csv")
    print(f">> macro_daily.csv  {macro.shape[0]} rows x {macro.shape[1]} cols  -> {proc}")
    return macro


def main() -> None:
    """Parses arguments, loads config, and collects the shared market/macro data."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--start", help="collection start (default: market.collect_start in config)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    market_cfg = dict(cfg.market)
    start = args.start or market_cfg.get("collect_start", "2000-01-01")
    collect_market(market_cfg, start, data_dir(cfg))


if __name__ == "__main__":
    main()
