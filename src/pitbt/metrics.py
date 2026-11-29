"""Performance statistics and significance tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def monthly_returns(equity: pd.Series) -> pd.Series:
    return equity.resample("ME").last().pct_change().dropna()


def cagr(equity: pd.Series) -> float:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def summary(equity: pd.Series, bench: pd.Series | None = None) -> dict:
    r = monthly_returns(equity)
    out = {
        "CAGR": cagr(equity),
        "Volatility": r.std() * np.sqrt(12),
        "Sharpe (rf=0)": r.mean() / r.std() * np.sqrt(12) if r.std() > 0 else np.nan,
        "Max drawdown": max_drawdown(equity),
    }
    if bench is not None:
        b = bench.reindex(equity.index).ffill()
        rb = monthly_returns(b)
        ex = (r - rb).dropna()
        te = ex.std() * np.sqrt(12)
        out.update(
            {
                "Excess CAGR": cagr(equity) - cagr(b),
                "Tracking error": te,
                "Information ratio": ex.mean() * 12 / te if te > 0 else np.nan,
                "t-stat excess": t_stat(ex),
                "Months": len(ex),
                "Hit rate vs bench": float((ex > 0).mean()),
            }
        )
    return out


def t_stat(excess: pd.Series, lags: int = 3) -> float:
    """t-statistic of the mean monthly excess return with Newey-West standard errors
    (robust to autocorrelation from overlapping holding periods)."""
    x = np.asarray(excess, dtype=float)
    n = len(x)
    if n < 12:
        return np.nan
    e = x - x.mean()
    var = e @ e / n
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        var += 2 * w * (e[lag:] @ e[:-lag]) / n
    se = np.sqrt(var / n)
    return float(x.mean() / se) if se > 0 else np.nan


def bootstrap_excess_cagr(r: pd.Series, rb: pd.Series, n_boot: int = 5000, block: int = 12, seed: int = 0) -> tuple[float, float]:
    """95% CI of annualised excess return via a moving-block bootstrap of monthly returns."""
    df = pd.concat([r, rb], axis=1).dropna().to_numpy()
    n = len(df)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    res = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        sample = df[idx]
        g = np.prod(1 + sample, axis=0) ** (12 / n) - 1
        res[i] = g[0] - g[1]
    return float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))


def information_ratio(excess: np.ndarray) -> float:
    excess = np.asarray(excess, dtype=float)
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(12))


def bootstrap_ir_diff(ex_a: pd.Series, ex_b: pd.Series, n_boot: int = 5000, block: int = 12, seed: int = 0,
                      ci: float = 0.90) -> tuple[float, float, float]:
    """CI and P(diff > 0) of IR(a) - IR(b), moving-block bootstrap on paired monthly excess returns."""
    x = pd.concat([ex_a, ex_b], axis=1).dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, n - block + 1, k)])[:n]
        s = x[idx]
        d[i] = information_ratio(s[:, 0]) - information_ratio(s[:, 1])
    tail = (1 - ci) / 2 * 100
    return float(np.percentile(d, tail)), float(np.percentile(d, 100 - tail)), float((d > 0).mean())


def deflated_sharpe(excess: pd.Series, trial_sharpes: list[float], n_trials: int) -> tuple[float, float, float]:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    excess: monthly returns of the selected strategy (here: excess over the benchmark).
    trial_sharpes: monthly (non-annualised) Sharpe ratios of all reproducible trials.
    Returns (DSR probability, observed monthly SR, expected max SR under the null).
    """
    x = np.asarray(excess, dtype=float)
    t = len(x)
    sr = x.mean() / x.std(ddof=1)
    g3 = float(stats.skew(x))
    g4 = float(stats.kurtosis(x, fisher=False))
    emc = 0.5772156649015329
    sd = float(np.std(trial_sharpes, ddof=1))
    sr0 = sd * ((1 - emc) * stats.norm.ppf(1 - 1 / n_trials) + emc * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(stats.norm.cdf(z)), float(sr), float(sr0)


def ols_newey_west(y: pd.Series, X: pd.DataFrame, lags: int = 3) -> pd.DataFrame:
    """OLS with an intercept; Newey-West (Bartlett) standard errors. Returns coef, t per regressor."""
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = df["y"].to_numpy()
    xv = np.column_stack([np.ones(len(df)), df[X.columns].to_numpy()])
    beta, *_ = np.linalg.lstsq(xv, yv, rcond=None)
    u = yv - xv @ beta
    xu = xv * u[:, None]
    s = xu.T @ xu
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        g = xu[lag:].T @ xu[:-lag]
        s += w * (g + g.T)
    inv = np.linalg.inv(xv.T @ xv)
    se = np.sqrt(np.diag(inv @ s @ inv))
    names = ["alpha"] + list(X.columns)
    return pd.DataFrame({"coef": beta, "t": beta / se}, index=names)


def harvey_hurdle(n_trials: int) -> float:
    """Bonferroni-style t-hurdle for n_trials tested configurations (two-sided, 5%).
    Harvey, Liu & Zhu (2016) argue new factors should clear t > 3 in any case."""
    return float(stats.norm.ppf(1 - 0.025 / max(n_trials, 1)))
