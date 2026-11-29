"""The most important tests in the repo: no number may be used before it was public."""
import pandas as pd

from pitbt.fundamentals import add_metrics, snapshot


def fact(concept, tag, end, val, filed, start=None):
    return {
        "cik": 1,
        "concept": concept,
        "tag": tag,
        "start": pd.Timestamp(start) if start else pd.NaT,
        "end": pd.Timestamp(end),
        "val": val,
        "filed": pd.Timestamp(filed),
        "form": "10-K",
        "accn": "x",
    }


def facts_two_years(restated_ocf_2021=None):
    rows = [
        # FY2020, filed 2021-02-20
        fact("ocf", "NetCashProvidedByUsedInOperatingActivities", "2020-12-31", 100, "2021-02-20", "2020-01-01"),
        fact("shares", "WeightedAverageNumberOfDilutedSharesOutstanding", "2020-12-31", 10, "2021-02-20", "2020-01-01"),
        # FY2021, filed 2022-02-18
        fact("ocf", "NetCashProvidedByUsedInOperatingActivities", "2021-12-31", 120, "2022-02-18", "2021-01-01"),
        fact("shares", "WeightedAverageNumberOfDilutedSharesOutstanding", "2021-12-31", 10, "2022-02-18", "2021-01-01"),
    ]
    if restated_ocf_2021 is not None:
        # FY2021 restated inside the FY2022 10-K, filed 2023-02-17
        rows.append(fact("ocf", "NetCashProvidedByUsedInOperatingActivities", "2021-12-31", restated_ocf_2021, "2023-02-17", "2021-01-01"))
    return pd.DataFrame(rows)


def test_filing_not_visible_before_filed_date():
    facts = facts_two_years()
    snap = snapshot(facts, pd.Timestamp("2022-02-18"), filing_lag_days=1)
    # FY2021 was filed on 2022-02-18 -> with a 1-day lag it is NOT yet usable that day
    assert snap.loc[0, "end"] == pd.Timestamp("2020-12-31")
    snap = snapshot(facts, pd.Timestamp("2022-02-19"), filing_lag_days=1)
    assert snap.loc[0, "end"] == pd.Timestamp("2021-12-31")
    assert snap.loc[0, "ocf"] == 120
    assert snap.loc[0, "ocf_prev"] == 100


def test_restatement_only_visible_after_it_was_filed():
    facts = facts_two_years(restated_ocf_2021=90)
    before = snapshot(facts, pd.Timestamp("2022-06-30"))
    assert before.loc[0, "ocf"] == 120  # original number
    after = snapshot(facts, pd.Timestamp("2023-03-31"), max_staleness_days=550)
    assert after.loc[0, "ocf"] == 90  # restated number, once it was public


def test_stale_fundamentals_are_dropped():
    facts = facts_two_years()
    snap = snapshot(facts, pd.Timestamp("2024-01-01"), max_staleness_days=550)
    assert snap.empty


def test_nothing_known_before_first_filing():
    facts = facts_two_years()
    assert snapshot(facts, pd.Timestamp("2021-01-15")).empty


def test_tag_priority_prefers_primary_tag():
    facts = facts_two_years()
    extra = pd.DataFrame(
        [fact("ocf", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", "2021-12-31", 999, "2022-02-18", "2021-01-01")]
    )
    snap = snapshot(pd.concat([facts, extra]), pd.Timestamp("2022-06-30"))
    assert snap.loc[0, "ocf"] == 120


def test_metrics_fcf_per_share_growth_counts_dilution():
    facts = facts_two_years()
    # dilution: shares double in FY2021
    facts.loc[(facts["concept"] == "shares") & (facts["end"] == pd.Timestamp("2021-12-31")), "val"] = 20
    m = add_metrics(snapshot(facts, pd.Timestamp("2022-06-30")))
    # FCF rose 100 -> 120 (+20%) but FCF per share fell 10 -> 6 (-40%)
    assert abs(m.loc[0, "fcfps_growth"] - (-0.4)) < 1e-12
