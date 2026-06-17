"""Download helpers for market and macro series (shared by market.py and stock.py)."""

import time
from typing import Optional

import pandas as pd


def fetch_yf(symbol: str, start: str, retries: int = 4) -> Optional[pd.DataFrame]:
    """Downloads an OHLCV series from yfinance with retries.

    Args:
        symbol: yfinance ticker symbol (e.g. ``"^TNX"`` or ``"NVDA"``).
        start: Inclusive start date as ``YYYY-MM-DD``.
        retries: Number of attempts before giving up.

    Returns:
        A date-indexed DataFrame with flattened columns, or ``None`` if all attempts fail.
    """
    import yfinance as yf
    for i in range(retries):
        try:
            df = yf.download(symbol, start=start, progress=False,
                             auto_adjust=False, threads=False)
            if df is not None and len(df):
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df.index = pd.to_datetime(df.index)
                return df
        except Exception as e:
            print(f"    [yf {symbol}] try {i + 1} failed: {repr(e)[:80]}")
        time.sleep(2 * (i + 1))
    print(f"    [yf {symbol}] !! collection failed")
    return None


def fetch_fred(series: str, start: str, retries: int = 4) -> Optional[pd.DataFrame]:
    """Downloads a FRED series via pandas-datareader with retries.

    Args:
        series: FRED series id (e.g. ``"CPIAUCSL"``).
        start: Inclusive start date as ``YYYY-MM-DD``.
        retries: Number of attempts before giving up.

    Returns:
        A single-column DataFrame, or ``None`` if all attempts fail.
    """
    from pandas_datareader import data as pdr
    for i in range(retries):
        try:
            df = pdr.DataReader(series, "fred", start=start)
            if df is not None and len(df):
                return df
        except Exception as e:
            print(f"    [fred {series}] try {i + 1} failed: {repr(e)[:80]}")
        time.sleep(2 * (i + 1))
    print(f"    [fred {series}] !! collection failed")
    return None
