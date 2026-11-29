import pandas as pd

from pitbt.prices import split_factor, unsplit


def test_split_factor_only_counts_splits_after_filing():
    splits = pd.DataFrame(
        {"date": pd.to_datetime(["2021-07-20", "2024-06-10"]), "ticker": ["NVDA", "NVDA"], "ratio": [4.0, 10.0]}
    )
    # 10-K filed 2024-02-21 -> only the June 2024 split must be applied
    assert split_factor(splits, "NVDA", pd.Timestamp("2024-02-21"), pd.Timestamp("2024-09-30")) == 10.0
    assert split_factor(splits, "NVDA", pd.Timestamp("2024-02-21"), pd.Timestamp("2024-03-31")) == 1.0
    assert split_factor(splits, "AAPL", pd.Timestamp("2020-01-01"), pd.Timestamp("2025-01-01")) == 1.0


def test_unsplit_restores_as_traded_prices():
    idx = pd.bdate_range("2024-06-05", periods=4)
    # 10:1 split on day 3: Yahoo shows the whole history divided by 10
    yahoo_close = pd.DataFrame({"NVDA": [100.0, 110.0, 12.0, 13.0]}, index=idx)
    splits = pd.DataFrame({"NVDA": [0.0, 0.0, 10.0, 0.0]}, index=idx)
    raw = unsplit(yahoo_close, splits)
    assert raw["NVDA"].tolist() == [1000.0, 1100.0, 12.0, 13.0]


def test_unsplit_multiple_splits_compound():
    idx = pd.bdate_range("2020-01-01", periods=3)
    close = pd.DataFrame({"X": [1.0, 1.0, 1.0]}, index=idx)
    splits = pd.DataFrame({"X": [0.0, 4.0, 10.0]}, index=idx)
    assert unsplit(close, splits)["X"].tolist() == [40.0, 10.0, 1.0]
