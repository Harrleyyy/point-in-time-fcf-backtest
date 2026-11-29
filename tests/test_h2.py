import numpy as np
import pandas as pd
import pytest

from pitbt.h2 import H2Params, build_portfolio, latest_known, score, sector_group, shares_now_and_prev, ttm

T = pd.Timestamp


def rec(rows):
    df = pd.DataFrame(rows, columns=["start", "end", "val", "filed"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


def test_ttm_from_10q_year_to_date():
    r = rec(
        [
            ("2020-01-01", "2020-12-31", 100, "2021-02-15"),  # FY2020
            ("2020-01-01", "2020-06-30", 40, "2021-08-01"),   # H1 2020 (comparative in the 2021 10-Q)
            ("2021-01-01", "2021-06-30", 60, "2021-08-01"),   # H1 2021 YTD
            ("2021-04-01", "2021-06-30", 35, "2021-08-01"),   # Q2 2021 alone (must not be used as YTD)
        ]
    )
    val, end, _ = ttm(r)
    assert val == 100 + 60 - 40
    assert end == T("2021-06-30")


def test_ttm_falls_back_to_annual_without_prior_ytd():
    r = rec([("2020-01-01", "2020-12-31", 100, "2021-02-15"), ("2021-01-01", "2021-03-31", 30, "2021-05-01")])
    val, end, _ = ttm(r)
    assert val == 100 and end == T("2020-12-31")


def test_ttm_uses_annual_when_fiscal_year_is_latest():
    r = rec([("2020-01-01", "2020-12-31", 100, "2021-02-15"), ("2020-07-01", "2020-09-30", 30, "2020-11-01")])
    assert ttm(r)[0] == 100


def test_latest_known_ignores_future_filings_and_prefers_restatement_known_by_then():
    facts = pd.DataFrame(
        {
            "cik": [1, 1, 1],
            "concept": ["ocf"] * 3,
            "tag": ["NetCashProvidedByUsedInOperatingActivities"] * 3,
            "start": pd.to_datetime(["2020-01-01"] * 3),
            "end": pd.to_datetime(["2020-12-31"] * 3),
            "val": [100.0, 90.0, 80.0],
            "filed": pd.to_datetime(["2021-02-15", "2022-02-15", "2023-02-15"]),
            "form": ["10-K"] * 3,
        }
    )
    assert latest_known(facts, T("2022-06-30"))["val"].tolist() == [90.0]


def test_shares_same_period_prior_year():
    r = rec(
        [
            ("2021-04-01", "2021-06-30", 110, "2021-08-01"),
            ("2021-01-01", "2021-06-30", 108, "2021-08-01"),
            ("2020-04-01", "2020-06-30", 100, "2021-08-01"),
        ]
    )
    now, prev, _, _ = shares_now_and_prev(r)
    assert (now, prev) == (110, 100)


def test_sector_groups():
    assert sector_group(3674) == "Technology hardware"  # semiconductors (3660-3679)
    assert sector_group(3714) == "Chemicals & other manufacturing"  # motor vehicle parts
    assert sector_group(3571) == "Technology hardware"
    assert sector_group(7372) == "Software & services"
    assert sector_group(2834) == "Health care"
    assert sector_group(None) == "Other"


def test_score_excludes_stock_missing_a_whole_theme():
    s = pd.DataFrame(
        {
            "fcf_yield": [0.1, 0.05, 0.02],
            "ebit_ev": [np.nan, 0.1, 0.05],
            "gross_profitability": [0.5, np.nan, 0.1],
            "net_issuance": [0.01, np.nan, 0.0],
            "mom_12_1": [0.2, 0.1, -0.1],
        },
        index=["A", "B", "C"],
    )
    sc = score(s, ["value", "quality", "momentum"])
    assert pd.isna(sc["B"])  # no quality data at all
    assert sc["A"] > sc["C"]
    assert pd.notna(score(s, ["value"])["B"])


def test_buffer_keeps_held_stock_inside_top80():
    tickers = [f"T{i:03d}" for i in range(200)]
    scores = pd.Series(np.linspace(1, 0, 200), index=tickers)
    sectors = {t: f"S{i % 10}" for i, t in enumerate(tickers)}
    p = H2Params(top_n=4, buffer_n=8, sector_cap_share=1.0)
    port = build_portfolio(scores, sectors, held=["T006", "T150"], p=p)
    assert "T006" in port      # rank 7 <= 8: kept by the buffer
    assert "T150" not in port  # far outside the buffer: sold
    assert port[:1] == ["T006"] and len(port) == 4


def test_sector_cap_limits_new_additions():
    tickers = [f"T{i}" for i in range(20)]
    scores = pd.Series(np.linspace(1, 0, 20), index=tickers)
    sectors = {t: ("Tech" if i < 10 else f"S{i % 5}") for i, t in enumerate(tickers)}
    p = H2Params(top_n=8, buffer_n=16, sector_cap_share=0.25)
    port = build_portfolio(scores, sectors, held=[], p=p)
    assert sum(sectors[t] == "Tech" for t in port) == 2
    assert len(port) == 8
