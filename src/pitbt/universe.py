"""Point-in-time S&P 500 membership.

Source: https://github.com/fja05680/sp500 (MIT licence) - one row per membership spell
(ticker, start_date, end_date). Using historical membership instead of today's index
removes the most obvious survivorship bias: companies that later dropped out of the index
are in the universe for the periods in which they actually were members.
"""
from __future__ import annotations

import pandas as pd
import requests

from .config import PROCESSED

SOURCE_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"
FILE = PROCESSED / "sp500_membership.parquet"


def download_membership() -> pd.DataFrame:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    resp = requests.get(SOURCE_URL, timeout=60)
    resp.raise_for_status()
    from io import StringIO

    df = pd.read_csv(StringIO(resp.text), parse_dates=["start_date", "end_date"])
    df["ticker"] = df["ticker"].str.strip()
    df.to_parquet(FILE, index=False)
    return df


def load_membership() -> pd.DataFrame:
    return pd.read_parquet(FILE)


def members_at(membership: pd.DataFrame, date: pd.Timestamp) -> list[str]:
    """Tickers that were index members on `date` (end_date NaT = still a member)."""
    date = pd.Timestamp(date)
    active = (membership["start_date"] <= date) & (
        membership["end_date"].isna() | (membership["end_date"] > date)
    )
    return sorted(membership.loc[active, "ticker"].unique())


def tickers_since(membership: pd.DataFrame, start: str) -> list[str]:
    """Every ticker that was a member at any point after `start`."""
    start = pd.Timestamp(start)
    mask = membership["end_date"].isna() | (membership["end_date"] > start)
    return sorted(membership.loc[mask, "ticker"].unique())


def to_yahoo(ticker: str) -> str:
    return ticker.replace(".", "-")
