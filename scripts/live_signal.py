"""Step 3: paper trading. Prints today's portfolio and saves it to paper_trading/.

Run once per quarter (after refreshing data with download_data.py). Before any real money is
invested, the strategy should run 1-2 years on paper. Committed with a date, the logged
portfolios form a forward track record that cannot be edited afterwards.

Uses the configuration chosen in-sample by run_backtest.py (results/key_numbers.json).

Usage:  python scripts/live_signal.py
"""
from __future__ import annotations

import json

from pitbt.config import RESULTS, ROOT, load_config
from pitbt.pipeline import Inputs, panel_at
from pitbt.strategy import Params, select


def chosen_params(cfg: dict) -> Params:
    f = cfg["filters"]
    label = json.loads((RESULTS / "key_numbers.json").read_text())["chosen_config"]
    method, top, nd = label.split("|")  # e.g. "composite|top40|nd/fcf<2"
    return Params(int(top[3:]), float(nd.split("<")[1]), f["min_fcf_after_sbc"], f["min_fcf_per_share_growth"], method)


def main() -> None:
    cfg = load_config()
    x = Inputs.load()
    today = x.raw_prices.index.max()
    df, _ = panel_at(today, x, cfg)
    p = chosen_params(cfg)
    picks = select(df, p)

    out = df.set_index("ticker").loc[picks, ["price", "shares_now", "fcf_sbc", "fcfps_growth", "net_debt_to_fcf"]]
    out["fcf_yield"] = out["fcf_sbc"] / (out["price"] * out["shares_now"])
    out = out.drop(columns="shares_now")
    print(f"Portfolio as of {today.date()} ({p.label()}), equal weight:")
    print(out.round(3).to_string())

    folder = ROOT / "paper_trading"
    folder.mkdir(exist_ok=True)
    out.assign(signal_date=today.date(), config=p.label()).to_csv(folder / f"{today.date()}.csv")
    print(f"saved to paper_trading/{today.date()}.csv")


if __name__ == "__main__":
    main()
