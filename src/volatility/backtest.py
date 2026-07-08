"""Value-at-Risk construction and formal coverage backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps


def var_from_sigma(sigma2: pd.Series, alpha: float, nu: pd.Series | float | None = None) -> pd.Series:
    """One-day Value-at-Risk (reported as a positive loss, in %).

    Assumes a zero conditional mean. With `nu` given, uses standardized
    Student-t quantiles; otherwise standard normal.
    """
    sigma = np.sqrt(sigma2)
    if nu is None or (np.isscalar(nu) and not np.isfinite(nu)):
        q = sps.norm.ppf(alpha)
        return pd.Series(-q * sigma, index=sigma2.index)
    nu_arr = pd.Series(nu, index=sigma2.index) if np.isscalar(nu) else nu
    q = sps.t.ppf(alpha, nu_arr) * np.sqrt((nu_arr - 2.0) / nu_arr)
    return -q * sigma


def hit_series(returns: pd.Series, var: pd.Series) -> pd.Series:
    """Indicator of VaR exceedances: 1 when the realized loss breaches VaR."""
    r, v = returns.align(var, join="inner")
    return (r < -v).astype(int)


def kupiec_pof(hits: pd.Series, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures test of unconditional coverage."""
    n, x = len(hits), int(hits.sum())
    pi = x / n
    if x in (0, n):
        lr = -2.0 * (n * np.log(1 - alpha) if x == 0 else n * np.log(alpha))
    else:
        lr = -2.0 * (
            (n - x) * np.log((1 - alpha) / (1 - pi)) + x * np.log(alpha / pi)
        )
    return lr, 1.0 - sps.chi2.cdf(lr, df=1)


def christoffersen_independence(hits: pd.Series) -> tuple[float, float]:
    """Christoffersen (1998) test of independence of exceedances."""
    h = hits.values
    pairs = list(zip(h[:-1], h[1:]))
    n00 = sum(1 for a, b in pairs if a == 0 and b == 0)
    n01 = sum(1 for a, b in pairs if a == 0 and b == 1)
    n10 = sum(1 for a, b in pairs if a == 1 and b == 0)
    n11 = sum(1 for a, b in pairs if a == 1 and b == 1)

    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def _ll(p, zeros, ones):
        if p in (0.0, 1.0):
            return 0.0
        return zeros * np.log(1 - p) + ones * np.log(p)

    ll_null = _ll(pi, n00 + n10, n01 + n11)
    ll_alt = _ll(pi01, n00, n01) + _ll(pi11, n10, n11)
    lr = -2.0 * (ll_null - ll_alt)
    return lr, 1.0 - sps.chi2.cdf(lr, df=1)


def conditional_coverage(hits: pd.Series, alpha: float) -> tuple[float, float]:
    """Joint Christoffersen test: correct coverage *and* independence."""
    lr_uc, _ = kupiec_pof(hits, alpha)
    lr_ind, _ = christoffersen_independence(hits)
    lr = lr_uc + lr_ind
    return lr, 1.0 - sps.chi2.cdf(lr, df=2)


def backtest_table(returns: pd.Series, var_panel: dict[str, pd.Series], alpha: float) -> pd.DataFrame:
    """Summary of coverage backtests for a panel of VaR forecasts."""
    rows = {}
    for name, var in var_panel.items():
        hits = hit_series(returns, var)
        _, p_uc = kupiec_pof(hits, alpha)
        _, p_ind = christoffersen_independence(hits)
        _, p_cc = conditional_coverage(hits, alpha)
        rows[name] = {
            "exceedances": int(hits.sum()),
            "expected": round(alpha * len(hits), 1),
            "hit rate (%)": 100.0 * hits.mean(),
            "Kupiec p": p_uc,
            "Christoffersen p": p_ind,
            "Cond. coverage p": p_cc,
        }
    return pd.DataFrame(rows).T
