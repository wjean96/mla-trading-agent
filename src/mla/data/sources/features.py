"""Technical-indicator functions for per-ticker stock panels."""

import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Computes the Wilder RSI of a close-price series.

    Args:
        close: Close-price series.
        period: Smoothing period.

    Returns:
        The RSI series (0-100).
    """
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Computes the Average True Range.

    Args:
        high: High-price series.
        low: Low-price series.
        close: Close-price series.
        period: Smoothing period.

    Returns:
        The ATR series.
    """
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def add_stock_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derives technical indicators from an OHLCV DataFrame.

    Computes returns, moving averages, RSI, MACD, Bollinger position, volume change,
    volatility, and ATR.

    Args:
        df: OHLCV DataFrame with ``Open/High/Low/Close/Volume`` columns.

    Returns:
        A DataFrame (same index) of indicator columns.
    """
    out = pd.DataFrame(index=df.index)
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    out["open"], out["high"], out["low"], out["close"], out["volume"] = o, h, l, c, v
    out["return_1d"] = c.pct_change() * 100
    out["return_5d"] = c.pct_change(5) * 100
    out["ma5"] = c.rolling(5).mean()
    out["ma20"] = c.rolling(20).mean()
    out["ma60"] = c.rolling(60).mean()
    out["ma5_vs_ma20"] = np.where(out["ma5"] >= out["ma20"], "above", "below")
    out["rsi_14"] = rsi(c, 14)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd"] = macd
    out["macd_hist"] = macd - signal
    out["macd_signal"] = np.where(macd >= signal, "bullish", "bearish")

    mid = c.rolling(20).mean()
    std = c.rolling(20).std()
    upper, lower = mid + 2 * std, mid - 2 * std
    pos = (c - lower) / (upper - lower)  # 0 = lower band, 1 = upper band.
    out["bollinger_pct"] = pos
    out["bollinger_position"] = pd.cut(
        pos, [-np.inf, 0.2, 0.8, np.inf], labels=["lower", "middle", "upper"]).astype(object)

    out["volume_change"] = v / v.rolling(20).mean()
    out["volatility_20d"] = c.pct_change().rolling(20).std() * 100
    out["atr_14"] = atr(h, l, c, 14)
    return out
