import numpy as np
import pandas as pd

from volatility_from_text.targets.realised_volatility import garman_klass_with_overnight_jump


def simulate_ohlc(n_days, n_steps, sigma_day, sigma_night, seed=0):
    """OHLC prices from a log random walk with known intraday and overnight volatility."""
    rng = np.random.default_rng(seed)
    night = rng.normal(0, sigma_night, n_days)
    intraday = rng.normal(0, sigma_day / np.sqrt(n_steps), (n_days, n_steps)).cumsum(axis=1)

    log_open = np.empty(n_days)
    log_close = np.empty(n_days)
    log_high = np.empty(n_days)
    log_low = np.empty(n_days)
    prev_close = np.log(100)

    for d in range(n_days):
        log_open[d] = prev_close + night[d]
        path = log_open[d] + np.concatenate([[0], intraday[d]])
        log_high[d], log_low[d], log_close[d] = path.max(), path.min(), path[-1]
        prev_close = log_close[d]

    index = pd.bdate_range("2010-01-04", periods=n_days)

    return pd.DataFrame({"Open": np.exp(log_open), 
                         "High": np.exp(log_high),
                         "Low": np.exp(log_low), 
                         "Close": np.exp(log_close)}, 
                         index=index)


def test_estimator_recovers_known_variance_on_average():
    # 1% intraday and 0.5% overnight volatility: true daily variance = 1 + 0.25 = 1.25 %²
    prices = simulate_ohlc(n_days=3000, n_steps=390, sigma_day=0.01, sigma_night=0.005)
    var = garman_klass_with_overnight_jump(prices)

    # Discrete sampling makes range estimators slightly low (about -5 to -10% with 390 steps)
    assert abs(var.mean() / 1.25 - 1) < 0.15


def test_first_day_is_nan_and_the_rest_are_not():
    prices = simulate_ohlc(n_days=50, n_steps=390, sigma_day=0.01, sigma_night=0.005)
    var = garman_klass_with_overnight_jump(prices)

    assert np.isnan(var.iloc[0])           # no previous close
    assert var.iloc[1:].notna().all()
    assert (var.iloc[1:] >= 0).all()


def test_pure_overnight_jump_is_measured_exactly():
    # Flat sessions (O = H = L = C) with a 2% gap between them: only the jump counts
    close = 100 * np.exp(0.02 * np.arange(3))
    prices = pd.DataFrame({"Open": close, 
                           "High": close, 
                           "Low": close, 
                           "Close": close},
                          index=pd.bdate_range("2010-01-04", periods=3))

    var = garman_klass_with_overnight_jump(prices)

    np.testing.assert_allclose(var.iloc[1:], 10_000 * 0.02**2)   # 4 %²
