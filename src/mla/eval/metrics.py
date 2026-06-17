#!/usr/bin/env python3
"""Backtest metrics — pure functions over an equity series / daily records.

Kept separate from the backtest engine so the numbers are reusable (and easy to unit-test).
All return values are plain Python floats/ints, ready to dump to JSON for the viz stage.
"""

from collections import defaultdict
from typing import List, Dict

import numpy as np


def total_return(equity: List[float]) -> float:
    """Total return over the series, in percent."""
    return float((equity[-1] / equity[0] - 1) * 100) if len(equity) >= 2 and equity[0] else 0.0


def sharpe(equity: List[float], periods: int = 252) -> float:
    """Annualized Sharpe ratio from the equity curve (risk-free = 0)."""
    eq = np.asarray(equity, dtype=float)
    if len(eq) < 3:
        return 0.0
    r = np.diff(eq) / eq[:-1]
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def max_drawdown(equity: List[float]) -> float:
    """Worst peak-to-trough drawdown, in percent (negative)."""
    eq = np.asarray(equity, dtype=float)
    if len(eq) < 2:
        return 0.0
    return float((eq / np.maximum.accumulate(eq) - 1).min() * 100)


def pnl_by_scenario(daily: List[Dict], key: str = "equity") -> Dict[str, float]:
    """Sums each day's equity change into that day's scenario bucket.

    Shows *where* the P&L came from (which regimes), using the per-day ``scenario`` label.

    Args:
        daily: Daily records (each with ``scenario`` and ``key``).
        key: The equity column to difference (``equity`` for the agent, ``bh_equity`` for B&H).

    Returns:
        ``scenario -> summed P&L`` over the window.
    """
    out: Dict[str, float] = defaultdict(float)
    for prev, cur in zip(daily, daily[1:]):
        out[cur.get("scenario", "?")] += float(cur[key] - prev[key])
    return {k: round(v, 2) for k, v in out.items()}


def summarize(daily: List[Dict], trades: List[Dict]) -> Dict:
    """Builds the per-ticker metric summary from daily records + closed trades.

    Args:
        daily: Daily records (``equity``, ``bh_equity``, ``scenario`` per day).
        trades: Closed trades (each with ``pnl_pct``).

    Returns:
        A JSON-ready metrics dict (agent vs buy & hold, risk, trade stats, by-scenario P&L).
    """
    eq = [d["equity"] for d in daily]
    bh = [d["bh_equity"] for d in daily]
    wins = [t for t in trades if t["pnl_pct"] > 0]
    return {
        "days": len(daily),
        "agent_return_pct": round(total_return(eq), 2),
        "buy_hold_return_pct": round(total_return(bh), 2),
        "excess_return_pct": round(total_return(eq) - total_return(bh), 2),
        "agent_sharpe": round(sharpe(eq), 2),
        "buy_hold_sharpe": round(sharpe(bh), 2),
        "agent_max_drawdown_pct": round(max_drawdown(eq), 2),
        "buy_hold_max_drawdown_pct": round(max_drawdown(bh), 2),
        "num_trades": len(trades),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
        "avg_trade_pnl_pct": round(float(np.mean([t["pnl_pct"] for t in trades])), 2) if trades else 0.0,
        "pnl_by_scenario_agent": pnl_by_scenario(daily, "equity"),
        "pnl_by_scenario_buy_hold": pnl_by_scenario(daily, "bh_equity"),
    }
