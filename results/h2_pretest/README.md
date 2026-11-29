# H2 factor pre-test: verdict

Specification: [`docs/preregistration/H2.md`](../../docs/preregistration/H2.md) §5.1 (v1.1, committed
before this test ran). Full generated output: [`RESULTS.md`](RESULTS.md).

## Result: pass condition met in all three tests

| Test | Period | IR value only | IR combination | 90 % CI of the difference |
|---|---|---:|---:|---|
| US, cash-flow/price (registered main) | 1963–2026 | 0.20 | **0.47** | +0.10 to +0.45 |
| US, book/market (comparison) | 1963–2026 | 0.26 | **0.58** | +0.14 to +0.51 |
| Developed ex US, book/market | 1990–2026 | 0.35 | **0.56** | −0.15 to +0.63 |

The registered question ("does the combination have a higher information ratio than value
alone, in the US and in Developed ex US?") is answered **yes**. In the US the difference is
clearly positive. Outside the US it points the same way, but its confidence interval includes
zero, so that half is weak evidence.

![Relative wealth](relative_wealth.png)

## What this does and does not mean for H2

1. **The combination works mainly by reducing risk, not by adding return.** In the US
   (cash-flow/price), value alone earned +1.6 % a year over the market and the combination
   +1.7 %. The tracking error, however, halves from 7.9 % to 3.6 %. The factors are nearly
   uncorrelated (value/quality −0.01, value/momentum −0.11), so their swings partly cancel.
   That matches the rationale in the pre-registration.
2. **The last decade looks much weaker.** For the registered US variant, the combination's
   information ratio was 0.74 in 1963–1990, 0.44 in 1991–2012 and **−0.04 in 2013–2026**. In the
   chart, its wealth relative to the market is flat since about 2009. This is exactly the
   period of the single-stock backtest, so H2 should not be expected to beat the S&P 500 there
   by much, if at all. It fits the post-publication decay found by McLean & Pontiff (2016).
3. **These are paper portfolios.** French returns are gross of costs and taxes, rebalanced
   monthly and value-weighted, with thousands of stocks. Momentum in particular trades a lot.
   With 10 bp per side and German tax, the excess return of about 1.7 % a year shrinks
   noticeably.
4. **Quality alone barely works outside the US** (IR 0.02). Its value there lies in hedging
   value (correlation −0.61), not in its own premium.

## Consequence

The factor logic behind H2 holds up in 63 years of US data and, more weakly, in 36 years of
international data. That justifies building the single-stock version as registered. The
expectation for 2012–2026 is lowered accordingly: roughly zero to slightly positive versus the
S&P 500 before tax. Any clearly better backtest result there would be a reason to look for
another bug first.
