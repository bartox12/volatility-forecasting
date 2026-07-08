# Volatility Forecasting & Value-at-Risk Backtesting

A self-contained empirical study of daily volatility on the S&P 500 (2000 → today):
from the stylized facts of equity returns, through a walk-forward forecasting contest
between EWMA, the GARCH family and HAR, to formal Value-at-Risk backtests — including
the case where the winner of the forecasting contest fails the risk test.

![One-day 99% VaR: EWMA vs GJR-t with filtered historical simulation](figures/var_backtest.png)

## What's inside

| Notebook | Question it answers |
|---|---|
| [`01_stylized_facts.ipynb`](notebooks/01_stylized_facts.ipynb) | What must a volatility model explain? Fat tails (t-fit ν ≈ 3), volatility clustering (ACF of \|r\| significant for 100+ lags), the leverage effect, and why the Parkinson high–low range beats squared returns as a variance proxy. |
| [`02_volatility_models.ipynb`](notebooks/02_volatility_models.ipynb) | Which model forecasts variance best? EWMA, GARCH(1,1)-n/t, GJR-GARCH-t, EGARCH-t and log-HAR compared in a strict walk-forward design (expanding window, monthly re-estimation, ~8.5 years out-of-sample) under QLIKE/MSE with Diebold–Mariano tests. |
| [`03_var_backtesting.ipynb`](notebooks/03_var_backtesting.ipynb) | Do the forecasts survive as *risk models*? One-day 95%/99% VaR tested with Kupiec and Christoffersen coverage tests, a diagnosis of two instructive failures, and the fix: filtered historical simulation. |

## Headline results

- **Asymmetry is real information.** GJR-t and EGARCH-t beat symmetric GARCH-t on
  out-of-sample QLIKE with Diebold–Mariano p-values < 0.01; the estimated news impact
  curves show negative shocks moving next-day variance several times more than
  positive ones.
- **HAR wins the point-forecast contest but fails VaR out of the box** — range-based
  variance is blind to overnight gaps, so its VaR band is systematically too tight
  (~9% hit rate at the 5% level). A single no-look-ahead scaling constant
  (mean r² / mean Parkinson variance ≈ 1.45) reconciles the two.
- **Every parametric quantile — normal *and* Student-t — under-covers at the 1%
  level** over this crisis-rich window (2018 volmageddon, COVID, 2022). Symmetric
  tails cannot match negatively skewed standardized residuals.
- **Filtered historical simulation fixes the tail.** Re-estimating the empirical
  quantile of standardized residuals at every refit brings exceedance counts within
  sampling error at both levels; **GJR-t + FHS** is the only model passing every
  coverage test at every level.

![Walk-forward volatility forecasts through the COVID crash](figures/oos_forecasts_covid.png)

## Methods

- **Data:** daily OHLC bars for `^GSPC` via [yfinance](https://github.com/ranaroussi/yfinance),
  cached locally on first run (`data/`, git-ignored).
- **Forecasting protocol:** one-day-ahead conditional variance; parameters re-estimated
  every 21 trading days on an expanding window; between refits, fixed parameters filter
  newly observed returns. No forecast uses information from its own day or later.
- **Evaluation:** QLIKE and variance-scale MSE against the Parkinson (1980) range
  proxy; Diebold–Mariano tests with Newey–West long-run variance.
- **Risk:** VaR from model-implied quantiles (standardized-t or normal) and from
  filtered historical simulation; Kupiec proportion-of-failures, Christoffersen
  independence and joint conditional-coverage tests.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bartox12/volatility-forecasting.git
cd volatility-forecasting
uv sync
uv run jupyter lab notebooks/
```

Run the notebooks in order — `02` writes the out-of-sample forecast panel that `03`
consumes. Price data download automatically on first use.

## Repository layout

```
├── notebooks/            three-part narrative analysis
├── src/volatility/       reusable package
│   ├── data.py           yfinance loader, log returns, Parkinson variance
│   ├── stats.py          stylized-facts diagnostics
│   ├── models.py         EWMA, GARCH wrappers, HAR, losses, Diebold–Mariano
│   ├── backtest.py       VaR construction, Kupiec & Christoffersen tests
│   └── plotting.py       shared style
├── figures/              exported figures used in this README
└── pyproject.toml        uv-managed environment
```

## References

- Parkinson (1980), *The extreme value method for estimating the variance of the rate of return*
- Bollerslev (1986), *Generalized autoregressive conditional heteroskedasticity*
- Glosten, Jagannathan & Runkle (1993), *On the relation between the expected value and the volatility of the nominal excess return on stocks*
- Kupiec (1995), *Techniques for verifying the accuracy of risk measurement models*
- Diebold & Mariano (1995), *Comparing predictive accuracy*
- Christoffersen (1998), *Evaluating interval forecasts*
- Barone-Adesi, Giannopoulos & Vosper (1999), *VaR without correlations for portfolios of derivative securities*
- Corsi (2009), *A simple approximate long-memory model of realized volatility*
- Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*
