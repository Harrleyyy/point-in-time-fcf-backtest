import pandas as pd

from pitbt.sec import fix_share_scale_with_price, normalize_share_scale


def test_outlier_in_millions_is_rescaled_to_units():
    facts = pd.DataFrame(
        {
            "cik": [1, 1, 1, 1],
            "concept": ["shares"] * 3 + ["ocf"],
            "val": [352_500_000.0, 351_500_000.0, 351.8, 5.0],  # PACCAR-style 10-K in millions
        }
    )
    out = normalize_share_scale(facts)
    assert out["val"].tolist()[:3] == [352_500_000.0, 351_500_000.0, 351_800_000.0]
    assert out["val"].iloc[3] == 5.0  # other concepts untouched


def test_stock_splits_are_not_mistaken_for_unit_errors():
    # NVDA: 4:1 (2021) and 10:1 (2024) -> share counts 40x apart, all correct
    vals = [620e6] * 6 + [2.5e9] * 6 + [24.5e9] * 3
    facts = pd.DataFrame({"cik": [1] * len(vals), "concept": ["shares"] * len(vals), "val": vals})
    assert normalize_share_scale(facts)["val"].tolist() == vals


def test_consistent_thousands_fixed_via_price_floor():
    shares = pd.Series([1_253_093.0, 900_000_000.0, 50_000_000.0])
    price = pd.Series([60.0, 50.0, 8.0])  # third: a genuinely small company worth $400m
    fixed = fix_share_scale_with_price(shares, price)
    assert fixed.tolist() == [1_253_093_000.0, 900_000_000.0, 50_000_000.0]
