"""Descriptive statistics for the stylized facts of asset returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.diagnostic import acorr_ljungbox


def summary_table(returns: pd.Series) -> pd.Series:
    """Moments and normality diagnostics for a return series."""
    jb_stat, jb_p = sps.jarque_bera(returns)
    return pd.Series(
        {
            "observations": len(returns),
            "mean (%)": returns.mean(),
            "std (%)": returns.std(),
            "skewness": sps.skew(returns),
            "excess kurtosis": sps.kurtosis(returns),
            "min (%)": returns.min(),
            "max (%)": returns.max(),
            "Jarque-Bera": jb_stat,
            "JB p-value": jb_p,
        }
    )


def ljung_box(series: pd.Series, lags: int = 20) -> pd.DataFrame:
    return acorr_ljungbox(series, lags=[lags], return_df=True)


def autocorr(series: pd.Series, max_lag: int = 100) -> pd.Series:
    """Sample autocorrelation function up to max_lag."""
    return pd.Series(
        [series.autocorr(lag) for lag in range(1, max_lag + 1)],
        index=range(1, max_lag + 1),
        name="acf",
    )


def leverage_correlation(returns: pd.Series, max_lag: int = 40) -> pd.Series:
    """Cross-correlation corr(r_t, |r_{t+k}|) for k = 1..max_lag.

    Negative values at positive lags are the signature of the leverage
    effect: losses raise future volatility more than gains do.
    """
    abs_r = returns.abs()
    out = {k: returns.corr(abs_r.shift(-k)) for k in range(1, max_lag + 1)}
    return pd.Series(out, name="leverage")
