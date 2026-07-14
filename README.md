# Volatility Forecasting & Value-at-Risk Backtesting

A study of how well different models predict day-to-day risk in the S&P 500
(2000 → today). Three notebooks walk through: what stock market volatility
actually looks like, a head-to-head forecasting comparison between classic
models (EWMA, the GARCH family, HAR), and a test of whether those forecasts
hold up as *risk* models — including the case where the best forecaster
fails the risk test.

![One-day 99% VaR: EWMA vs GJR-t with filtered historical simulation](figures/var_backtest.png)

## What's inside

| Notebook | Question it answers |
|---|---|
| [`01_stylized_facts.ipynb`](notebooks/01_stylized_facts.ipynb) | What does S&P 500 volatility look like? Extreme days happen far more often than a normal distribution predicts, calm and turbulent periods come in long streaks, and market drops raise volatility more than rallies do. Also: why the daily high–low range measures variance better than squared returns. |
| [`02_volatility_models.ipynb`](notebooks/02_volatility_models.ipynb) | Which model predicts tomorrow's variance best? EWMA, GARCH(1,1), GJR-GARCH, EGARCH and HAR compared in a walk-forward setup: each model only ever sees past data, is re-fit monthly, and is scored on ~8.5 years of unseen data. |
| [`03_var_backtesting.ipynb`](notebooks/03_var_backtesting.ipynb) | Are the forecasts good enough for risk management? Each forecast becomes a one-day Value-at-Risk limit (a loss threshold that should only be breached 5% or 1% of days), and statistical tests check whether breaches happen as rarely — and as randomly — as they should. Two models fail in instructive ways, and one fix repairs both. |

## Headline results

- **Bad news moves volatility more than good news.** Models that let drops and
  rallies affect volatility differently (GJR, EGARCH) forecast significantly
  better than the symmetric GARCH — the difference is large enough that it is
  very unlikely to be luck (p < 0.01).
- **The most accurate forecaster fails the risk test out of the box.** HAR wins
  the forecasting contest, but it is built on intraday high–low ranges, which
  miss overnight gaps. Its risk limits end up too tight: breached on ~9% of
  days instead of the target 5%. A single scaling constant, estimated without
  peeking at future data, closes the gap.
- **Standard distributions underestimate the worst days.** Both the normal and
  the Student-t assumption produce too many breaches at the 1% level over this
  period (which includes the 2018 "volmageddon", COVID and 2022) — real crash
  days are more skewed to the downside than either distribution allows.
- **Letting the model learn from its own past errors fixes the tail.** Filtered
  historical simulation — setting the risk limit from the empirical distribution
  of the model's past standardized errors instead of a textbook formula — brings
  breach counts back in line. **GJR-t + FHS** is the only setup that passes
  every coverage test at both risk levels.

![Walk-forward volatility forecasts through the COVID crash](figures/oos_forecasts_covid.png)

## Methods

- **Data:** daily open/high/low/close prices for `^GSPC` via
  [yfinance](https://github.com/ranaroussi/yfinance), cached locally on first
  run (`data/`, git-ignored).
- **Forecasting protocol:** one-day-ahead variance forecasts. Parameters are
  re-estimated every 21 trading days on an expanding window of past data; no
  forecast ever uses information from its own day or later.
- **Evaluation:** forecasts are scored against the Parkinson (1980) high–low
  range estimate of realized variance, using QLIKE and squared-error loss;
  Diebold–Mariano tests check whether differences between models are
  statistically significant.
- **Risk:** one-day 95% and 99% VaR, from model-implied quantiles (normal or
  Student-t) and from filtered historical simulation; backtested with the
  Kupiec and Christoffersen coverage tests.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bartox12/volatility-forecasting.git
cd volatility-forecasting
uv sync
uv run jupyter lab notebooks/
```

Run the notebooks in order — `02` writes the out-of-sample forecast panel that `03`
consumes. Price data downloads automatically on first use.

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
