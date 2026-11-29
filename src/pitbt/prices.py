"""Daily prices from Yahoo Finance (dividend- and split-adjusted closes = total return proxy).

Known limitation (documented in the README): Yahoo drops most delisted tickers, so stocks
that went bankrupt or were acquired are often missing. `coverage_report` quantifies the gap.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf

from .config import PROCESSED
from .universe import to_yahoo

PRICES_FILE = PROCESSED / "prices_usd.parquet"          # adjusted closes -> returns
RAW_PRICES_FILE = PROCESSED / "prices_raw_usd.parquet"  # as-traded closes -> valuation signals
SPLITS_FILE = PROCESSED / "splits.parquet"              # date, ticker, ratio
BENCH_FILE = PROCESSED / "benchmarks_usd.parquet"
FX_FILE = PROCESSED / "eurusd.parquet"


def _download(tickers: list[str], start: str) -> pd.DataFrame:
    data = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=True, group_by="column")
    if data.empty:
        return pd.DataFrame()
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]].set_axis(tickers, axis=1)
    return close.dropna(how="all", axis=1)


def unsplit(close: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Undo Yahoo's retroactive split adjustment.

    Yahoo's "Close" is divided by every split that happened LATER. Combining it with the share
    count from an old 10-K would understate the market cap of every future splitter - i.e. of
    the biggest future winners - and make them look cheap: a look-ahead bias.
    as-traded price(t) = Close(t) * product of split ratios strictly after t.
    """
    s = splits.reindex_like(close).fillna(0.0).replace(0.0, 1.0)
    incl = s.iloc[::-1].cumprod().iloc[::-1]  # product of splits on or after t
    return close * (incl / s)


def download_prices(tickers: list[str], start: str = "2011-01-01", batch: int = 100) -> pd.DataFrame:
    yahoo = {t: to_yahoo(t) for t in tickers}
    back = {v: k for k, v in yahoo.items()}
    adj, raw, splits = [], [], []
    ylist = sorted(set(yahoo.values()))
    for i in range(0, len(ylist), batch):
        chunk = ylist[i : i + batch]
        data = yf.download(chunk, start=start, auto_adjust=False, actions=True, progress=False, threads=True, group_by="column")
        adj.append(data["Adj Close"].dropna(how="all", axis=1))
        raw.append(unsplit(data["Close"], data["Stock Splits"]).dropna(how="all", axis=1))
        s = data["Stock Splits"].stack()
        splits.append(s[s > 0].rename("ratio").reset_index().set_axis(["date", "ticker", "ratio"], axis=1))
        print(f"  prices: {min(i + batch, len(ylist))}/{len(ylist)}")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = {}
    for frames, path in ((adj, PRICES_FILE), (raw, RAW_PRICES_FILE)):
        df = pd.concat(frames, axis=1).rename(columns=back)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.to_parquet(path)
        out[path] = df
    sp = pd.concat(splits, ignore_index=True)
    sp["ticker"] = sp["ticker"].map(lambda t: back.get(t, t))
    sp["date"] = pd.to_datetime(sp["date"]).dt.tz_localize(None)
    sp.to_parquet(SPLITS_FILE, index=False)
    return out[PRICES_FILE]


def split_factor(splits: pd.DataFrame, ticker: str, after: pd.Timestamp, until: pd.Timestamp) -> float:
    """Product of split ratios with after < date <= until (to bring an old share count up to date)."""
    s = splits[(splits["ticker"] == ticker) & (splits["date"] > after) & (splits["date"] <= until)]
    return float(s["ratio"].prod()) if len(s) else 1.0


def download_benchmarks(symbols: dict[str, str], fx_symbol: str, start: str = "2011-01-01") -> None:
    bench = _download(list(symbols.values()), start)
    bench.index = pd.to_datetime(bench.index).tz_localize(None)
    bench.to_parquet(BENCH_FILE)
    fx = _download([fx_symbol], start)
    fx.index = pd.to_datetime(fx.index).tz_localize(None)
    fx.columns = ["eurusd"]
    fx.to_parquet(FX_FILE)


def to_eur(prices_usd: pd.DataFrame, eurusd: pd.Series) -> pd.DataFrame:
    """EURUSD=X quotes USD per EUR, so EUR price = USD price / EURUSD."""
    fx = eurusd.reindex(prices_usd.index).ffill().bfill()
    return prices_usd.div(fx, axis=0)


def load_prices_eur() -> tuple[pd.DataFrame, pd.DataFrame]:
    fx = pd.read_parquet(FX_FILE)["eurusd"]
    stocks = pd.read_parquet(PRICES_FILE)
    bench = pd.read_parquet(BENCH_FILE)
    # trading calendar = US trading days (from SPY)
    cal = bench["SPY"].dropna().index
    stocks = stocks.reindex(cal)
    bench = bench.reindex(cal)
    return to_eur(stocks, fx), to_eur(bench, fx)
