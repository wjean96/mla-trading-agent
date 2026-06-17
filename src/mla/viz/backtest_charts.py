#!/usr/bin/env python3
"""Stage 8 (viz) — charts from a backtest run's CSVs.

Reads ``results/backtest/<run>/{<T>_daily.csv, summary.json}`` and writes ``figures/``:
    <T>_equity.png       agent vs buy & hold equity, scenario background bands, buy/sell markers
    <T>_by_scenario.png  per-scenario P&L, agent vs buy & hold

Labels are English (no font dependency). Pure read of the structured backtest output — the
backtest produces data, this produces pictures.

Run:
    python -m mla.viz.backtest_charts                       # cfg.eval.backtest window
    python -m mla.viz.backtest_charts --run 2025-01-01_2025-12-31
"""

import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mla.config import load_config, ROOT

# scenario -> background colour (calm green/grey, hot orange/purple, bearish red)
SCEN_COLOR = {"uptrend": "#d2ecd2", "sideways": "#ededed", "high_volatility": "#ffe2b3",
              "downtrend": "#f5d0d0", "event_shock": "#e3c6ec"}
SCEN_ORDER = ["uptrend", "sideways", "high_volatility", "downtrend", "event_shock"]


def _scenario_bands(ax, dates, scen) -> None:
    """Shades contiguous same-scenario date runs as background bands."""
    start = 0
    for i in range(1, len(scen) + 1):
        if i == len(scen) or scen[i] != scen[start]:
            end = dates[i] if i < len(dates) else dates[-1]
            ax.axvspan(dates[start], end, color=SCEN_COLOR.get(scen[start], "#fff"), lw=0)
            start = i


def plot_equity(ticker: str, df: pd.DataFrame, out: Path) -> None:
    """Plots agent vs buy & hold equity with scenario bands and buy/sell markers."""
    dates = pd.to_datetime(df["date"])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    _scenario_bands(ax, dates.tolist(), df["scenario"].tolist())
    ax.plot(dates, df["equity"], label="MLA agent", color="#1f5fbf", lw=1.9)
    ax.plot(dates, df["bh_equity"], label="Buy & Hold", color="#666", lw=1.4, ls="--")
    for act, mk, col in [("Open Long", "^", "green"), ("Sell", "v", "red")]:
        sel = df[df["applied"] == act]
        if len(sel):
            ax.scatter(pd.to_datetime(sel["date"]), sel["equity"], marker=mk, color=col,
                       s=42, zorder=5, edgecolor="k", linewidth=0.3, label=act)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SCEN_COLOR[s]) for s in SCEN_ORDER]
    leg1 = ax.legend(handles, SCEN_ORDER, loc="upper left", fontsize=7, title="scenario", ncol=2)
    ax.add_artist(leg1)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"{ticker} — 2025 out-of-sample backtest (equity, scenario bands)")
    ax.set_ylabel("equity ($)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_by_scenario(ticker: str, m: dict, out: Path) -> None:
    """Bar chart of per-scenario P&L, agent vs buy & hold."""
    sa, sb = m["pnl_by_scenario_agent"], m["pnl_by_scenario_buy_hold"]
    order = [s for s in SCEN_ORDER if s in sa or s in sb]
    x, w = np.arange(len(order)), 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, [sa.get(s, 0) for s in order], w, label="MLA agent", color="#1f5fbf")
    ax.bar(x + w / 2, [sb.get(s, 0) for s in order], w, label="Buy & Hold", color="#bbb")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=15, fontsize=8)
    ax.set_title(f"{ticker} — P&L by market scenario (2025)")
    ax.set_ylabel("P&L ($)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> None:
    """Generates equity + by-scenario charts for each ticker in a backtest run."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--run", help="results/backtest/<run> (default: cfg.eval.backtest window)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bt = cfg.eval.backtest
    run = args.run or f"{bt['start']}_{bt['end']}"
    run_dir = ROOT / cfg.paths["results_dir"] / "backtest" / run
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    for t, m in summary["tickers"].items():
        df = pd.read_csv(run_dir / f"{t}_daily.csv")
        plot_equity(t, df, fig_dir / f"{t}_equity.png")
        plot_by_scenario(t, m, fig_dir / f"{t}_by_scenario.png")
        print(f">> {t}: figures -> {fig_dir}/{t}_{{equity,by_scenario}}.png")


if __name__ == "__main__":
    main()
