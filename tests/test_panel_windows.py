"""The target and the HAR features must never share a session, and never look the wrong way."""
import numpy as np
import pandas as pd
import pytest

from volatility_from_text.features.past_volatility import past_volatility_features
from volatility_from_text.targets.realised_volatility import forward_log_variance

HORIZON = 21
SESSIONS = pd.bdate_range("2015-01-01", periods=120)
T0 = SESSIONS[60]


@pytest.fixture
def var():
    rng = np.random.default_rng(0)
    return pd.Series(rng.lognormal(0, 0.5, len(SESSIONS)), index=SESSIONS)


def test_changing_the_future_does_not_change_the_features(var):
    changed = var.copy()
    changed.loc[T0:] *= 100                       # t0 and every later session

    assert past_volatility_features(changed, T0) == past_volatility_features(var, T0)


def test_changing_the_past_does_not_change_the_target(var):
    changed = var.copy()
    changed.iloc[: var.index.get_loc(T0)] *= 100  # every session before t0, t0 excluded

    assert forward_log_variance(changed, T0, HORIZON) == forward_log_variance(var, T0, HORIZON)


def test_target_starts_at_t0_and_features_end_the_session_before(var):
    # A spike on t0 must move the target and leave the features untouched
    spiked = var.copy()
    spiked.loc[T0] *= 1_000

    assert forward_log_variance(spiked, T0, HORIZON) > forward_log_variance(var, T0, HORIZON)
    assert past_volatility_features(spiked, T0) == past_volatility_features(var, T0)


def test_target_uses_exactly_horizon_sessions(var):
    # The session right after the window must not affect the target
    i = var.index.get_loc(T0)
    changed = var.copy()
    changed.iloc[i + HORIZON] *= 1_000

    assert forward_log_variance(changed, T0, HORIZON) == forward_log_variance(var, T0, HORIZON)


@pytest.mark.parametrize("t0", [pd.Timestamp("2015-03-07"),   # a Saturday: not a session
                                SESSIONS[10]])                # fewer than 22 past sessions
def test_features_are_nan_without_enough_past(var, t0):
    assert np.isnan(past_volatility_features(var, t0)).all()


@pytest.mark.parametrize("t0", [pd.Timestamp("2015-03-07"),   # a Saturday: not a session
                                SESSIONS[-10]])               # fewer than 21 sessions ahead
def test_target_is_nan_without_a_full_window(var, t0):
    assert np.isnan(forward_log_variance(var, t0, HORIZON))
