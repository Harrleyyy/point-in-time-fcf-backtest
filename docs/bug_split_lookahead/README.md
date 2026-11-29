# Archived: results WITH the split look-ahead bug

These files are the output of the first full run, kept on purpose.

* Out-of-sample excess return vs. MSCI World: **+11.2 % p.a.**, t = 2.65
* Most-held stocks: BKNG, NVDA, CMG, LRCX, KLAC, ORLY. All of them split later.
* FCF yields of NVDA and AAPL in the signal panel: up to 370 %.

Cause: Yahoo's prices are divided by all *future* splits. Multiplied by the share count of the
10-K that was current at the time, they understate the market cap of future splitters by the
split factor. Future splitters are mostly future winners, so the strategy "knew" which stocks
would rise.

After the fix (`src/pitbt/prices.py::unsplit` and `split_factor`): **+2.4 % p.a.**, t = 1.00. See the main README.

Lesson: an implausibly good backtest is a bug report, not a result.
