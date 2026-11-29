# H2 verdict: rejected

Hypothesis, rules and criteria: [`docs/preregistration/H2.md`](../../docs/preregistration/H2.md)
(v1.0 committed before any code; v1.1–v1.3 document every change and why).
Full generated output: [`RESULTS.md`](RESULTS.md).

**Value + quality + momentum with a holding buffer did not beat the S&P 500, did not beat a
cheap quality ETF after tax, and has no alpha once its factor exposures are accounted for.**
By the pre-registered rules, H2 is rejected. The conclusion for an investor is the one the
registration wrote down in advance: *then just take the ETF.*

![Equity curves](equity_curves.png)

## The registered criteria

| Criterion | Result | Outcome |
|---|---|---|
| **H2a:** IR vs S&P 500 higher than H1 | V1 0.01 vs H1 0.18 (90 % CI of the difference −0.39 to +0.15) | not accepted |
| **H2b:** after-tax excess vs MSCI World > 0 **and** Deflated Sharpe Ratio ≥ 0.90 | +0.6 pp (12.04 % vs 11.41 %), but DSR 0.78 | not accepted |
| **Kill 1:** better than QUAL after tax | V1 11.41 % vs QUAL 13.31 % (from 2013-07) | **rejects H2** |
| **Kill 2:** Fama-French 5 + momentum alpha with t ≥ 2 | −0.78 % p.a., t = −0.55 | **rejects H2** |
| **Kill 3:** survivorship simulation, median after-tax excess > 0 | −8.4 % (1,000 runs) | **rejects H2** |

## What happened, and why

1. **Before tax, V1 simply *was* the S&P 500:** 15.2 % vs 15.3 % CAGR (2012–2026, EUR), with a
   tracking error of 7.4 %. That is a lot of active risk for no return.
2. **The factor regression explains it.** V1 loads on size (SMB 0.24, from equal weighting),
   profitability (RMW 0.32) and investment (CMA 0.21), exactly the intended tilts. What is left
   over is −0.8 % a year. The strategy is a more expensive way to hold known factors, and those
   factors did poorly in US large caps after 2012. That matches the factor pre-test, which found
   the combination's US edge to be about zero since 2009.
3. **Momentum barely survives annual rebalancing.** Its loading is 0.03. The registration warned
   about this (§2, "known tension"). V2 without momentum did better (13.4 % after tax), but V1
   was fixed in advance. Promoting V2 after seeing the results would be exactly the
   cherry-picking the registration exists to prevent.
4. **The buffer did reduce trading:** one-way turnover of 39 % *per year*, versus about 31 % per
   *quarter* for H1. Taxes were not the decisive problem this time. The missing excess return was.
5. **The survivorship criterion was too harsh, but it does not decide the verdict.** It assumes
   every missing company loses 50 % every year. With ~16 % of index members missing, that costs
   about 8 percentage points a year and would reject almost any strategy, the equal-weight index
   included. Kill criteria 1 and 2 reject H2 on their own. Lesson for the next registration:
   calibrate a stress test on known cases (e.g. delisting returns, Shumway 1997) before fixing
   its threshold.

## Process notes

* Two data bugs were found by inspecting signal extremes **before** looking at performance:
  share counts reported in millions/thousands (PACCAR, McDonald's, ConocoPhillips), and then a
  bug in the first fix itself, which mistook NVIDIA's stock splits for a unit error. Both are
  documented in the registration's version history, including the results of the runs made
  with them (also "rejected").
* Diagnostics: on average 335 eligible stocks per signal date; 30 % have no gross-profit data
  (service companies; their quality score comes from net issuance alone); 4 % are excluded for
  a missing theme.

## Next

H2 is closed. Paper trading (tier A) is not started for a rejected hypothesis. A new idea needs
a new registration, H3, with the lessons above: no momentum on annual rebalancing, a calibrated
survivorship stress test, and the honest expectation that the bar to beat is a cheap ETF after
tax.
