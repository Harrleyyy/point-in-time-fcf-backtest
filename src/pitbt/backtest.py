"""Daily portfolio simulation with transaction costs and (simplified) German taxation.

Design choices that keep the backtest honest:
* Signals are computed on date t with data known at t; trades execute at the close of the
  NEXT trading day (no same-bar execution).
* Every buy creates a tax lot (shares, cost basis in EUR). Sales consume lots FIFO, as
  required in Germany. Realised gains/losses accumulate per calendar year; a net gain is
  taxed, a net loss is carried forward. The tax bill is paid out of the portfolio at the
  first rebalance of the following year (that is when it is roughly due).
* Final values are also shown "after liquidation", i.e. as if everything were sold on the
  last day and taxed - the fair way to compare against a buy-and-hold ETF.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Lot:
    shares: float
    cost_eur: float  # total cost basis incl. purchase costs


@dataclass
class TaxState:
    rate: float
    realised_this_year: float = 0.0
    loss_carryforward: float = 0.0  # <= 0
    liability: float = 0.0          # tax owed, not yet paid
    paid_total: float = 0.0

    def close_year(self) -> None:
        net = self.realised_this_year + self.loss_carryforward
        if net > 0:
            self.liability += self.rate * net
            self.loss_carryforward = 0.0
        else:
            self.loss_carryforward = net
        self.realised_this_year = 0.0


@dataclass
class Result:
    equity: pd.Series                 # daily portfolio value (EUR), after taxes paid so far
    holdings: dict                    # rebalance date -> list of tickers
    turnover: pd.Series               # one-way turnover per rebalance
    costs_paid: float
    taxes_paid: float
    final_after_liquidation: float
    initial: float
    trades: list = field(default_factory=list)


def run(
    prices_eur: pd.DataFrame,
    targets: dict[pd.Timestamp, list[str]],
    cost_bps: float = 10.0,
    tax_rate: float = 0.0,
    initial: float = 100_000.0,
    execution_lag: int = 1,
) -> Result:
    """Simulate equal-weight target portfolios.

    prices_eur: daily close prices in EUR (index = trading days, columns = tickers).
    targets: signal date -> list of tickers to hold (equal weight) until the next signal.
    """
    px = prices_eur.ffill()  # a missing quote keeps the last price (delisted = frozen value)
    days = px.index
    cost = cost_bps / 10_000

    # map each signal date to its execution day
    exec_days: dict[pd.Timestamp, list[str]] = {}
    for sig_date, tickers in sorted(targets.items()):
        pos = days.searchsorted(pd.Timestamp(sig_date), side="right") - 1 + execution_lag
        if 0 <= pos < len(days):
            exec_days[days[pos]] = tickers

    cash = initial
    lots: dict[str, deque[Lot]] = {}
    tax = TaxState(rate=tax_rate)
    costs_paid = 0.0
    equity = pd.Series(np.nan, index=days)
    turnover = {}
    holdings_log = {}
    started = False
    current_year = None

    def position_value(t: str, price_row) -> float:
        return sum(l.shares for l in lots[t]) * price_row[t]

    for day in days:
        row = px.loc[day]
        if current_year is not None and day.year != current_year:
            tax.close_year()
        current_year = day.year

        if day in exec_days:
            started = True
            target = [t for t in exec_days[day] if t in row.index and pd.notna(row[t]) and row[t] > 0]
            # pay outstanding taxes before rebalancing
            if tax.liability > 0:
                cash -= tax.liability
                tax.paid_total += tax.liability
                tax.liability = 0.0
            value_before = cash + sum(position_value(t, row) for t in lots)
            traded = 0.0

            # 1) sell everything not in target, and trim / top up the rest towards equal weight
            n = max(len(target), 1)
            target_value = value_before * (1 - cost) / n if target else 0.0
            for t in list(lots):
                cur_val = position_value(t, row)
                desired = target_value if t in target else 0.0
                if cur_val > desired + 1e-9:
                    sell_val = cur_val - desired
                    sell_shares = sell_val / row[t]
                    gain, proceeds = _sell_fifo(lots[t], sell_shares, row[t], cost)
                    tax.realised_this_year += gain
                    cash += proceeds
                    costs_paid += sell_val * cost
                    traded += sell_val
                    if sum(l.shares for l in lots[t]) < 1e-9:
                        del lots[t]
            # 2) buy up to target
            for t in target:
                cur_val = position_value(t, row) if t in lots else 0.0
                buy_val = target_value - cur_val
                if buy_val > 1e-9:
                    buy_val = min(buy_val, cash / (1 + cost))
                    if buy_val <= 1e-9:
                        continue
                    shares = buy_val / row[t]
                    lots.setdefault(t, deque()).append(Lot(shares, buy_val * (1 + cost)))
                    cash -= buy_val * (1 + cost)
                    costs_paid += buy_val * cost
                    traded += buy_val
            turnover[day] = traded / value_before / 2 if value_before > 0 else 0.0
            holdings_log[day] = target

        if started:
            equity[day] = cash + sum(position_value(t, row) for t in lots)

    # liquidation value: sell everything on the last day and settle all taxes
    last = px.iloc[-1]
    final = cash - tax.liability
    realised = tax.realised_this_year
    for t, q in lots.items():
        shares = sum(l.shares for l in q)
        proceeds = shares * last[t] * (1 - cost)
        realised += proceeds - sum(l.cost_eur for l in q)
        final += proceeds
    net = realised + tax.loss_carryforward
    final -= tax_rate * max(net, 0.0)

    return Result(
        equity=equity.dropna(),
        holdings=holdings_log,
        turnover=pd.Series(turnover),
        costs_paid=costs_paid,
        taxes_paid=tax.paid_total,
        final_after_liquidation=final,
        initial=initial,
    )


def _sell_fifo(q: deque, shares: float, price: float, cost: float) -> tuple[float, float]:
    """Sell `shares` FIFO. Returns (realised gain EUR, net proceeds EUR)."""
    proceeds = shares * price * (1 - cost)
    basis = 0.0
    remaining = shares
    while remaining > 1e-12 and q:
        lot = q[0]
        take = min(lot.shares, remaining)
        basis += lot.cost_eur * take / lot.shares
        lot.cost_eur -= lot.cost_eur * take / lot.shares
        lot.shares -= take
        remaining -= take
        if lot.shares < 1e-12:
            q.popleft()
    return proceeds - basis, proceeds


def buy_and_hold_etf(
    prices_eur: pd.Series,
    start: pd.Timestamp,
    cost_bps: float = 10.0,
    tax_rate: float = 0.0,
    partial_exemption: float = 0.30,
    initial: float = 100_000.0,
    execution_lag: int = 1,
) -> Result:
    """Benchmark: buy the ETF once, hold, sell at the end. Taxed only at liquidation,
    with the 30% partial exemption (Teilfreistellung) for equity funds.
    The annual Vorabpauschale is ignored (see docs/METHODOLOGY.md)."""
    px = prices_eur.dropna()
    pos = px.index.searchsorted(pd.Timestamp(start), side="right") - 1 + execution_lag
    px = px.iloc[pos:]
    cost = cost_bps / 10_000
    shares = initial / (1 + cost) / px.iloc[0]
    equity = shares * px
    proceeds = equity.iloc[-1] * (1 - cost)
    gain = proceeds - initial
    tax_due = tax_rate * (1 - partial_exemption) * max(gain, 0.0)
    return Result(
        equity=equity,
        holdings={},
        turnover=pd.Series(dtype=float),
        costs_paid=initial - initial / (1 + cost) + equity.iloc[-1] * cost,
        taxes_paid=0.0,
        final_after_liquidation=proceeds - tax_due,
        initial=initial,
    )
