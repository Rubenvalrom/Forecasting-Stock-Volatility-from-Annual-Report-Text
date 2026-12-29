"""The splits, models, losses and significance tests that decide whether the text improves the forecast."""
import numpy as np
import pandas as pd
import pytest

from volatility_from_text.evaluation.losses import mse, qlike
from volatility_from_text.evaluation.significance import clark_west_diff, diebold_mariano_test, newey_west_max_lags
from volatility_from_text.evaluation.splits import target_end_date, walk_forward_split
from volatility_from_text.models.baselines import predict_mean, predict_ols

HORIZON = 21
SESSIONS = pd.bdate_range("2012-01-02", "2017-12-29")


def test_target_end_counts_the_first_session():
    assert target_end_date("2014-12-22", SESSIONS, horizon=1) == pd.Timestamp("2014-12-22")
    assert target_end_date("2014-12-22", SESSIONS, HORIZON) == pd.Timestamp("2015-01-19")

    with pytest.raises(AssertionError):
        target_end_date("2014-12-20", SESSIONS, HORIZON)   # a Saturday: not a session


def test_train_only_holds_targets_that_end_before_the_first_test_report():
    df = pd.DataFrame({"first_tradable_date": pd.to_datetime(["2014-10-15", "2014-12-22", "2015-01-05", "2016-02-19"])})
    df["target_end"] = [target_end_date(t0, SESSIONS, HORIZON) for t0 in df["first_tradable_date"]]

    # The target of the December report ends on 2015-01-19, after the first test report: purged
    train, test = walk_forward_split(df, 2015)
    assert train.tolist() == [True, False, False, False]
    assert test.tolist() == [False, False, True, False]

    # One year later its target is already known, so it enters the train set
    train, test = walk_forward_split(df, 2016)
    assert train.tolist() == [True, True, True, False]
    assert test.tolist() == [False, False, False, True]


def test_qlike_penalizes_more_a_forecast_that_falls_short():
    true_vol = pd.Series([2.0, 2.0, 2.0])
    pred = pd.Series([2.0, 1.0, 3.0])   # perfect, falls short by 1, too high by 1

    assert qlike(true_vol, pred).tolist() == pytest.approx([0, 0.718, 0.368], abs=1e-3)


def test_max_lags_is_the_largest_of_the_rule_and_the_overlap():
    assert newey_west_max_lags(45, 4) == 3
    assert newey_west_max_lags(45, 10) == 9   # the overlap of the windows is longer than the rule


def test_diebold_mariano_changes_sign_with_the_differential():
    # Positive mean: the large model has a lower loss
    diff = pd.Series(np.random.default_rng(0).normal(0.5, 1, 45))

    stat, p_value, _ = diebold_mariano_test(diff, max_lags=3, horizon=4, alternative="greater")
    opposite_stat, opposite_p_value, _ = diebold_mariano_test(-diff, max_lags=3, horizon=4, alternative="greater")

    assert p_value < 0.05
    assert opposite_stat == pytest.approx(-stat)
    assert opposite_p_value > 0.95


def test_clark_west_diff_matches_the_long_formula():
    actual = pd.Series([1.0, -0.5, 0.2, 2.0])
    small = pd.Series([0.4, 0.1, 0.2, 1.0])
    large = pd.Series([0.7, 0.3, -0.6, 1.5])

    # Loss differential plus the adjustment for the noise of the large model
    expected = mse(actual, small) - (mse(actual, large) - (small - large) ** 2)

    assert clark_west_diff(actual, small, large).tolist() == pytest.approx(expected.tolist())
    assert np.allclose(clark_west_diff(actual, small, small), 0)   # same forecast: no difference


def test_predict_mean_does_not_look_at_the_test_targets():
    train = pd.DataFrame({"target_21d": [1.0, 2.0, 6.0]})
    test = pd.DataFrame({"target_21d": [2.0, 4.0]}, index=[3, 4])
    changed = test.assign(target_21d=1e6)

    assert predict_mean(train, test).tolist() == pytest.approx([3, 3])
    pd.testing.assert_series_equal(predict_mean(train, changed), predict_mean(train, test))


def test_predict_ols_recovers_an_exact_line_with_a_single_test_report():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 5.0]})
    train["target_21d"] = 2 + 3 * train["x"]
    test = pd.DataFrame({"x": [4.0, 10.0]}, index=[4, 5])

    pred, _ = predict_ols(train, test, cols=["x"])
    assert pred.tolist() == pytest.approx([14, 32])

    # With one row every column is constant, and the intercept must still be added
    pred, _ = predict_ols(train, test.iloc[[0]], cols=["x"])
    assert pred.tolist() == pytest.approx([14])
