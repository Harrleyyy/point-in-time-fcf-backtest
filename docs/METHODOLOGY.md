# Methodology

This document explains every modelling decision, why it was made, and which bias it is meant
to prevent. A good backtest is mostly a list of things that were deliberately *not* done.

## 1. Research question

> Can a simple, rules-based free-cash-flow strategy, built only from data that was public at
> the time, beat the MSCI World after trading costs and German taxes, out of sample?

The prior expectation, written down before running anything: roughly between −2 % and +2 %
per year versus the MSCI World, with higher volatility. Published anomalies lose about half of
their return after publication (McLean & Pontiff, 2016), and FCF/quality screens are
standard practice at quantitative funds.

## 2. Return decomposition (why free cash flow?)

Over long horizons, a stock's return is approximately

```
return ≈ dividend yield + growth of FCF per share + change in valuation (price / FCF)
```

The valuation term cannot trend forever, so over decades cash-flow growth dominates. Over
shorter horizons the valuation term can swamp everything. Example: FCF per share grows 10 % a
year for 10 years, but the multiple falls from 50x to 25x → `1.10 × (25/50)^(1/10) − 1 ≈ +2.6 %`
a year. Hence the strategy combines a **quality filter** (cash flow, growth, debt) with a
**price discipline** (ranking by FCF yield).

## 3. Data

| Data | Source | Point-in-time? |
|---|---|---|
| Index membership | [fja05680/sp500](https://github.com/fja05680/sp500): historical S&P 500 membership spells | Yes |
| Fundamentals | SEC EDGAR XBRL *company facts* API, every fact with its `filed` date | Yes |
| Industry (to exclude financials) | SEC EDGAR submissions (SIC code) | Current value (rarely changes) |
| Prices | Yahoo Finance, split- and dividend-adjusted closes (total-return proxy) | Survivors only (see §7) |
| Benchmarks | iShares ETFs: URTH (MSCI World), SPY, RSP, QUAL | Real, investable products |
| FX | EURUSD from Yahoo Finance; all results are in EUR | – |

### Fundamental definitions

Taken from annual reports (10-K) only, fiscal-year durations of 350–380 days.

| Item | XBRL tags (first available wins) |
|---|---|
| Operating cash flow | `NetCashProvidedByUsedInOperatingActivities`, …`ContinuingOperations` |
| Capital expenditure | `PaymentsToAcquirePropertyPlantAndEquipment`, `PaymentsToAcquireProductiveAssets`, … |
| Stock-based compensation | `ShareBasedCompensation`, `AllocatedShareBasedCompensationExpense` |
| Debt | `LongTermDebt` (or `LongTermDebtNoncurrent`) + `ShortTermBorrowings`/`CommercialPaper` |
| Cash | `CashAndCashEquivalentsAtCarryingValue`, … |
| Shares | `WeightedAverageNumberOfDilutedSharesOutstanding` |

Derived metrics:

* **FCF after SBC** = operating cash flow − capex − stock-based compensation. SBC is a real
  cost to shareholders even though it does not reduce reported free cash flow.
* **FCF per share growth** uses *diluted* share counts, so dilution counts against a company.
  Growth is only defined from a positive base.
* **Net debt / FCF** = (debt − cash) / FCF after SBC.
* **FCF yield** = FCF after SBC / (price × diluted shares), price in USD at the signal date.

Financial companies (SIC 6000–6799) are excluded, as is standard in the academic literature:
for banks and insurers, operating cash flow mixes in customer deposits and float.

## 4. Avoiding look-ahead bias

* A number is only visible after its EDGAR **filing date** plus a one-day lag
  (`fundamentals.snapshot`). If the company later restates a number, the backtest keeps using
  the original until the restatement was filed. Tests: `tests/test_point_in_time.py`.
* Fundamentals older than 550 days are ignored (no zombie data).
* Signals are calculated on quarter-end dates; trades execute at the close of the **next**
  trading day (`backtest.run`, `execution_lag`). Test: `test_execution_happens_on_next_day_close`.
* Index membership is the membership on the signal date, not today's list.
* Valuation uses **as-traded prices**. Yahoo prices are retroactively split-adjusted; combined
  with an old share count they make every future splitter look cheap (see
  `docs/bug_split_lookahead/`). `prices.unsplit` reverses all splits after the signal date.
  Returns are computed from dividend- and split-adjusted prices. Test: `tests/test_prices.py`.

## 5. Avoiding overfitting

* The baseline rules in `config/strategy.yaml` were written down before the first run.
* **In-sample** (2012-06 to 2018-12): a small grid of 8 parameter combinations plus the
  baseline (9 in total) is evaluated. The configuration with the highest in-sample
  information ratio against the MSCI World is chosen.
* **Out-of-sample** (2019-01 to today): the chosen configuration is evaluated once. The OOS
  results of *all* configurations are reported too, so the reader can see how much the
  in-sample winner degrades.
* **Significance:** t-statistics use Newey-West standard errors (monthly data, 3 lags). With 9
  tried configurations, the Bonferroni hurdle at 5 % is t ≈ 2.8; Harvey, Liu & Zhu (2016)
  suggest t > 3 for new factors. A 95 % confidence interval for the excess return is computed
  with a 12-month block bootstrap.

## 6. Costs and taxes

* **Trading costs:** 10 bp per side on the traded amount (commission, half spread, slippage).
  Realistic for liquid US large caps through a low-cost broker. Turnover is reported.
* **German tax (simplified):** 26.375 % (Abgeltungsteuer + Soli, no church tax) on realised
  gains. Lots are sold FIFO. Gains and losses are netted per calendar year; a net loss is
  carried forward. Tax is paid out of the portfolio at the first rebalance of the next year.
* **Benchmark ETF:** bought once, sold at the end, taxed with the 30 % partial exemption
  (Teilfreistellung). The investor defers all tax until the sale, which is a real advantage
  of buy-and-hold over an actively rebalanced portfolio.
* **Simplifications** (listed so nobody mistakes them for features):
  * Dividends are reinvested untaxed in both strategy and benchmark (adjusted prices). In
    reality both are taxed (dividends vs. distributions/Vorabpauschale), roughly symmetrically.
  * The ETF's annual Vorabpauschale is ignored. It was zero in 2015–2022 (negative or zero
    base rate) and is small afterwards.
  * The tax-free allowance (Sparerpauschbetrag, EUR 1,000) is ignored because it depends on
    portfolio size.
  * US withholding tax on dividends and the 15 % credit are ignored.

## 7. Known biases that remain (and in which direction they push)

| Issue | Effect on results | Mitigation |
|---|---|---|
| **Survivorship in prices:** Yahoo drops delisted tickers. Bankrupt or acquired members are missing | Universe looks **better** than reality | The **universe equal-weight** portfolio is built from exactly the same data. Strategy vs. universe isolates the selection effect from this bias. RSP (a real equal-weight ETF) shows how large the bias is |
| **Ticker → CIK mapping** uses today's SEC ticker list. Renamed or delisted companies are lost; a reused ticker can point to the wrong company | Coverage loss (see `results/data_coverage.csv`) | Coverage is reported per date; one row per CIK |
| **Annual data only:** fundamentals update once a year (10-K) | Signals are up to ~15 months stale | Conservative; quarterly data would be a natural extension |
| **US only:** the universe is the S&P 500, the benchmark is the MSCI World (~70 % US) | Part of the excess return is a US vs. rest-of-world bet | SPY is shown as a second benchmark |
| **Multiple share classes** (e.g. GOOG/GOOGL) | Market cap can be off | One line per company |

## 8. What would make the result more credible

1. Commercial point-in-time data incl. delisted stocks (CRSP/Compustat, Refinitiv).
2. Quarterly (TTM) fundamentals from 10-Q filings.
3. A longer out-of-sample period: the strategy is logged quarterly in `paper_trading/`, so the
   live track record is verifiable.
