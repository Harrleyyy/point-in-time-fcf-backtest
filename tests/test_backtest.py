import numpy as np
import pandas as pd
import pytest

from pitbt.backtest import buy_and_hold_etf, run
from pitbt.metrics import harvey_hurdle, t_stat
from pitbt.strategy import Params, select


def prices(days, **cols):
    idx = pd.bdate_range("2020-01-01", periods=days)
    return pd.DataFrame(cols, index=idx)


def test_execution_happens_on_next_day_close():
    # price jumps on day 2; a signal on day 1 must NOT capture the jump at day-1 prices
    px = prices(5, A=[10.0, 10.0, 20.0, 20.0, 20.0])
    res = run(px, {px.index[0]: ["A"]}, cost_bps=0, execution_lag=1)
    assert res.equity.index[0] == px.index[1]
    px2 = prices(5, A=[10.0, 20.0, 20.0, 20.0, 20.0])
    res2 = run(px2, {px2.index[0]: ["A"]}, cost_bps=0, execution_lag=1)
    # bought at 20 on day 1 -> no gain from the jump
    assert res2.equity.iloc[-1] == pytest.approx(100_000)


def test_costs_reduce_value():
    px = prices(3, A=[10.0, 10.0, 10.0])
    res = run(px, {px.index[0]: ["A"]}, cost_bps=100, execution_lag=0)
    assert res.equity.iloc[-1] < 100_000
    assert res.costs_paid == pytest.approx(100_000 * 0.99 / 1.0 * 0.01, rel=0.02)


def test_tax_on_realised_gain_paid_next_year():
    idx = pd.to_datetime(["2020-12-01", "2020-12-15", "2021-01-04", "2021-01-05"])
    px = pd.DataFrame({"A": [10.0, 20.0, 20.0, 20.0], "B": [10.0, 10.0, 10.0, 10.0]}, index=idx)
    targets = {idx[0]: ["A"], idx[1]: ["B"], idx[2]: ["B"]}
    res = run(px, targets, cost_bps=0, tax_rate=0.25, execution_lag=0)
    # gain of 100k realised in 2020 -> 25k tax paid at first rebalance of 2021
    assert res.taxes_paid == pytest.approx(25_000)
    assert res.final_after_liquidation == pytest.approx(175_000)


def test_loss_carryforward_offsets_later_gain():
    idx = pd.to_datetime(["2020-06-01", "2020-07-01", "2021-06-01", "2021-07-01", "2022-01-03"])
    px = pd.DataFrame({"A": [10.0, 5.0, 5.0, 5.0, 5.0], "B": [10.0, 10.0, 20.0, 20.0, 20.0]}, index=idx)
    # 2020: A loses 50k. 2021: B gains 50k -> net zero, no tax
    targets = {idx[0]: ["A"], idx[1]: ["B"], idx[3]: ["A"], idx[4]: ["A"]}
    res = run(px, targets, cost_bps=0, tax_rate=0.25, execution_lag=0)
    assert res.taxes_paid == pytest.approx(0.0, abs=1e-6)


def test_etf_benchmark_partial_exemption():
    px = prices(3, X=[10.0, 15.0, 20.0])["X"]
    res = buy_and_hold_etf(px, px.index[0], cost_bps=0, tax_rate=0.25, partial_exemption=0.3, execution_lag=0)
    # gain 100k, taxable 70k, tax 17.5k
    assert res.final_after_liquidation == pytest.approx(182_500)


def test_select_applies_filters_and_ranks_by_fcf_yield():
    m = pd.DataFrame(
        {
            "ticker": ["CHEAP", "PRICEY", "DEBT", "SHRINK"],
            "price": [10.0, 100.0, 10.0, 10.0],
            "shares": [100.0, 100.0, 100.0, 100.0],
            "fcf_sbc": [100.0, 100.0, 100.0, 100.0],
            "net_debt_to_fcf": [0.5, 0.5, 9.0, 0.5],
            "fcfps_growth": [0.1, 0.1, 0.1, -0.2],
        }
    )
    assert select(m, Params(top_n=5, max_net_debt_to_fcf=3)) == ["CHEAP", "PRICEY"]


def test_ols_newey_west_recovers_alpha_and_beta():
    from pitbt.metrics import ols_newey_west

    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(0, 0.04, 2000))
    y = 0.002 + 1.2 * x + rng.normal(0, 0.01, 2000)
    res = ols_newey_west(y, x.to_frame("mkt"))
    assert res.loc["alpha", "coef"] == pytest.approx(0.002, abs=0.0006)
    assert res.loc["mkt", "coef"] == pytest.approx(1.2, abs=0.02)
    assert res.loc["alpha", "t"] > 5


def test_deflated_sharpe_penalises_many_trials():
    from pitbt.metrics import deflated_sharpe

    rng = np.random.default_rng(4)
    ex = pd.Series(rng.normal(0.004, 0.02, 180))
    few, _, _ = deflated_sharpe(ex, [0.0, 0.05, 0.1], n_trials=3)
    many, _, _ = deflated_sharpe(ex, [0.0, 0.05, 0.1], n_trials=100)
    assert 0 <= many < few <= 1


def test_t_stat_and_hurdle():
    rng = np.random.default_rng(1)
    assert abs(t_stat(pd.Series(rng.normal(0, 0.02, 600)))) < 3
    assert t_stat(pd.Series(rng.normal(0.01, 0.01, 600))) > 5
    assert harvey_hurdle(8) > harvey_hurdle(1)
