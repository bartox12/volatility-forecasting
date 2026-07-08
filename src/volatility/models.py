"""Volatility models and walk-forward forecasting.

All forecasts are one-day-ahead conditional variances produced without
look-ahead: model parameters are re-estimated periodically on data up to
the forecast origin only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model

GARCH_SPECS: dict[str, dict] = {
    "GARCH-n": dict(vol="GARCH", p=1, o=0, q=1, dist="normal"),
    "GARCH-t": dict(vol="GARCH", p=1, o=0, q=1, dist="t"),
    "GJR-t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
    "EGARCH-t": dict(vol="EGARCH", p=1, o=1, q=1, dist="t"),
}


def ewma_variance(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA: sigma2_{t+1} = lam * sigma2_t + (1 - lam) * r_t^2.

    The value indexed at date t is the forecast for date t, formed at t-1.
    """
    r2 = returns**2
    sigma2 = r2.ewm(alpha=1 - lam, adjust=False).mean().shift(1)
    sigma2.name = "EWMA"
    return sigma2.dropna()


def fit_garch(returns: pd.Series, **spec):
    """Fit an arch-package model on the full sample (for in-sample analysis)."""
    return arch_model(returns, mean="Zero", **spec).fit(disp="off")


def rolling_garch_forecast(
    returns: pd.Series,
    oos_start: str,
    refit_every: int = 21,
    **spec,
) -> pd.DataFrame:
    """Walk-forward one-step variance forecasts with periodic re-estimation.

    Parameters are refit every `refit_every` trading days on an expanding
    window; between refits the fitted parameters filter the newly observed
    returns. Returns a frame indexed by target date with columns
    ``sigma2``, ``nu`` (degrees of freedom, NaN for normal innovations) and
    ``q01``/``q05`` — empirical quantiles of the in-sample standardized
    residuals used for filtered historical simulation.
    """
    am = arch_model(returns, mean="Zero", **spec)
    dates = returns.index
    first = dates.searchsorted(pd.Timestamp(oos_start))

    frames = []
    for i0 in range(first, len(dates), refit_every):
        origin = dates[i0 - 1]
        res = am.fit(last_obs=origin, disp="off", show_warning=False)
        fc = res.forecast(horizon=1, start=origin, reindex=False)
        block = fc.variance["h.1"].iloc[: min(refit_every, len(dates) - i0)]
        target_idx = dates[i0 : i0 + len(block)]
        nu = res.params.get("nu", np.nan)
        q01, q05 = np.nanquantile(res.std_resid, [0.01, 0.05])
        frames.append(
            pd.DataFrame(
                {"sigma2": block.values, "nu": nu, "q01": q01, "q05": q05},
                index=target_idx,
            )
        )

    return pd.concat(frames)


def har_features(rv: pd.Series) -> pd.DataFrame:
    """Daily, weekly and monthly log-RV components of the HAR model."""
    log_rv = np.log(rv)
    return pd.DataFrame(
        {
            "d": log_rv,
            "w": log_rv.rolling(5).mean(),
            "m": log_rv.rolling(22).mean(),
        }
    ).dropna()


def rolling_har_forecast(rv: pd.Series, oos_start: str, refit_every: int = 21) -> pd.Series:
    """Walk-forward one-step forecasts from a log-HAR-RV regression.

    log RV_{t+1} = b0 + bd log RV_t + bw log RV_{t-4:t} + bm log RV_{t-21:t}.
    Forecasts include the lognormal smearing correction exp(s^2 / 2).
    """
    X = sm.add_constant(har_features(rv))
    y = np.log(rv).reindex(X.index)

    dates = X.index
    first = dates.searchsorted(pd.Timestamp(oos_start))

    preds = {}
    fit = None
    for i in range(first, len(dates)):
        if fit is None or (i - first) % refit_every == 0:
            fit = sm.OLS(y.iloc[1 : i + 1].values, X.iloc[:i].values).fit()
        mu = float(fit.predict(X.iloc[[i]].values)[0])
        preds[dates[i]] = np.exp(mu + 0.5 * fit.mse_resid)

    out = pd.Series(preds, name="HAR")
    out.index = out.index + pd.tseries.offsets.BDay(0)
    return _shift_to_target(out, rv.index)


def _shift_to_target(origin_indexed: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Re-index a forecast series from origin dates to target (next trading) dates."""
    pos = calendar.searchsorted(origin_indexed.index) + 1
    keep = pos < len(calendar)
    return pd.Series(origin_indexed.values[keep], index=calendar[pos[keep]], name=origin_indexed.name)


def qlike(forecast: pd.Series, proxy: pd.Series) -> pd.Series:
    """QLIKE loss: robust to noise in the volatility proxy (Patton, 2011)."""
    f, a = forecast.align(proxy, join="inner")
    return np.log(f) + a / f


def se_var(forecast: pd.Series, proxy: pd.Series) -> pd.Series:
    """Squared error on the variance scale."""
    f, a = forecast.align(proxy, join="inner")
    return (f - a) ** 2


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int = 10) -> tuple[float, float]:
    """Diebold-Mariano test with a Newey-West long-run variance.

    Negative statistic means model A has lower average loss than model B.
    """
    d = (loss_a - loss_b).dropna().values
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    lrv = dc @ dc / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        lrv += 2.0 * w * (dc[k:] @ dc[:-k]) / n
    stat = dbar / np.sqrt(lrv / n)
    from scipy import stats as sps

    return stat, 2.0 * (1.0 - sps.norm.cdf(abs(stat)))
