#!/usr/bin/env python3
"""Stage 8 — closed-loop backtest of the trading agent over a held-out window.

For each ticker in ``cfg.eval.backtest``, walks **every trading day** in ``[start, end]``, builds
the same observable input the agent was trained on (via the shared assembler), lets the agent
choose an action, applies it through the long-only state machine, and tracks cash / position /
equity. Buy & hold is the baseline.

The trained agent should be the one trained with ``train_cutoff`` < ``backtest.start`` so the
window is a true held-out future.

Outputs (``results/backtest/<run>/``):
    <T>_daily.csv   date, price, agent_action, applied, position, cash, shares, equity, bh_equity, scenario, reason
    <T>_trades.csv  entry/exit date+price, pnl_pct, holding_days
    summary.json    per-ticker + aggregate metrics (return, vs B&H, sharpe, max_dd, by-scenario)

Run:
    python -m mla.eval.backtest                                      # cfg.eval.backtest
    python -m mla.eval.backtest --tickers NVDA --start 2025-01-01 --end 2025-12-31
"""

import json
import argparse
from pathlib import Path

import pandas as pd

from mla.config import load_config, data_dir, ROOT
from mla.infer import load_student, generate_json
from mla.labeling.assemble_inputs import load_ticker_data, build_observable_input, classify_scenario
from mla.labeling.build_sft import INSTRUCTION
from mla.eval import metrics


def backtest_ticker(ticker: str, model, tok, data: dict, days, initial_cash: float) -> tuple:
    """Runs the closed-loop backtest for one ticker over ``days``.

    Args:
        ticker: Ticker symbol.
        model: Loaded trading agent.
        tok: Its tokenizer.
        data: The dict from :func:`mla.labeling.assemble_inputs.load_ticker_data`.
        days: Sorted list of trading-day timestamps in the window.
        initial_cash: Starting cash.

    Returns:
        ``(daily_records, trades)``.
    """
    panel = data["panel"]
    position, cash, shares = "cash", float(initial_cash), 0.0
    entry_price = entry_i = None
    bh_shares = initial_cash / float(panel.loc[days[0]]["close"])
    daily, trades = [], []

    for i, day in enumerate(days):
        price = float(panel.loc[day]["close"])
        if position == "long":
            ps = {"current_position": "long", "entry_price": round(entry_price, 2),
                  "unrealized_return": round((price - entry_price) / entry_price * 100, 2),
                  "holding_period": i - entry_i}
        else:
            ps = {"current_position": "cash", "entry_price": None,
                  "unrealized_return": None, "holding_period": 0}

        inp = build_observable_input(ticker, day, data, ps)
        pred = generate_json(model, tok, INSTRUCTION, inp)
        action, reason = pred.get("action"), (pred.get("reason") or "")[:300]

        # apply through the long-only state machine (illegal actions collapse to Hold)
        if position == "cash" and action == "Open Long":
            shares, entry_price, entry_i, cash, position = cash / price, price, i, 0.0, "long"
            applied = "Open Long"
        elif position == "long" and action == "Sell":
            cash = shares * price
            trades.append({"entry_date": str(days[entry_i].date()), "entry_price": round(entry_price, 2),
                           "exit_date": str(day.date()), "exit_price": round(price, 2),
                           "pnl_pct": round((price - entry_price) / entry_price * 100, 2),
                           "holding_days": i - entry_i})
            shares, position, entry_price = 0.0, "cash", None
            applied = "Sell"
        else:
            applied = "Hold Long" if position == "long" else "Hold Cash"

        daily.append({
            "date": str(day.date()), "price": round(price, 2),
            "agent_action": action, "applied": applied, "position": position,
            "cash": round(cash, 2), "shares": round(shares, 4),
            "equity": round(cash + shares * price, 2), "bh_equity": round(bh_shares * price, 2),
            "scenario": classify_scenario(inp["trend_context"], inp["macro_features"]),
            "reason": reason,
        })
    return daily, trades


def main() -> None:
    """Backtests each ticker in the config window and writes structured results for viz."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: cfg.eval.backtest.universe")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--run", help="results subfolder name (default: <start>_<end>)")
    ap.add_argument("--limit-days", type=int, default=0, help="cap trading days (debug)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    bt = cfg.eval.backtest
    tickers = args.tickers or list(bt["universe"])
    start = pd.Timestamp(args.start or bt["start"])
    end = pd.Timestamp(args.end or bt["end"])
    cash = float(bt.get("initial_cash", 10000))
    run = args.run or f"{start.date()}_{end.date()}"
    out_dir = ROOT / cfg.paths["results_dir"] / "backtest" / run
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"== backtest {run}: {tickers} | cash {cash:.0f} ==")
    model, tok = load_student("trading_agent", cfg)

    summary = {"run": run, "window": [str(start.date()), str(end.date())],
               "initial_cash": cash, "tickers": {}}
    for t in tickers:
        data = load_ticker_data(t, ddir)
        days = [d for d in data["panel"].index if start <= d <= end]
        if args.limit_days:
            days = days[:args.limit_days]
        if not days:
            print(f"   [skip] {t}: no trading days in window")
            continue
        daily, trades = backtest_ticker(t, model, tok, data, days, cash)
        pd.DataFrame(daily).to_csv(out_dir / f"{t}_daily.csv", index=False)
        pd.DataFrame(trades).to_csv(out_dir / f"{t}_trades.csv", index=False)
        m = metrics.summarize(daily, trades)
        summary["tickers"][t] = m
        print(f"   {t}: agent {m['agent_return_pct']:+.1f}% vs B&H {m['buy_hold_return_pct']:+.1f}% "
              f"| {m['num_trades']} trades, win {m['win_rate_pct']:.0f}%, maxDD {m['agent_max_drawdown_pct']:.1f}%")

    per = summary["tickers"].values()
    if per:
        summary["aggregate"] = {
            "mean_agent_return_pct": round(sum(m["agent_return_pct"] for m in per) / len(per), 2),
            "mean_buy_hold_return_pct": round(sum(m["buy_hold_return_pct"] for m in per) / len(per), 2),
            "mean_excess_return_pct": round(sum(m["excess_return_pct"] for m in per) / len(per), 2),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f">> results -> {out_dir}")


if __name__ == "__main__":
    main()
