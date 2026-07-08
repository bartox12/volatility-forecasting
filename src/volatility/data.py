"""Price data loading and return/volatility construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parents[2] / "data"

TRADING_DAYS = 252


def load_prices(ticker: str = "^GSPC", start: str = "2000-01-01", refresh: bool = False) -> pd.DataFrame:
    """Download daily OHLCV data from Yahoo Finance, with a local CSV cache."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{ticker.strip('^').lower()}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.to_csv(cache)
    return df


def log_returns(close: pd.Series, scale: float = 100.0) -> pd.Series:
    """Daily log returns, in percent by default (the natural unit for GARCH)."""
    r = scale * np.log(close).diff().dropna()
    r.name = "return"
    return r


def parkinson_variance(high: pd.Series, low: pd.Series, scale: float = 100.0) -> pd.Series:
    """Parkinson (1980) range-based daily variance estimate.

    Uses the intraday high-low range instead of squared close-to-close
    returns; roughly five times more efficient as a spot-variance proxy.
    """
    hl = np.log(high / low) * scale
    pv = hl**2 / (4.0 * np.log(2.0))
    pv.name = "parkinson_var"
    return pv.dropna()


def annualize_vol(daily_sigma: pd.Series) -> pd.Series:
    """Convert a daily sigma (in %) to annualized volatility (in %)."""
    return daily_sigma * np.sqrt(TRADING_DAYS)
