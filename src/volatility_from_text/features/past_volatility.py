import pandas as pd
import numpy as np


MONTH = 22      # Sessions of the monthly feature: Corsi uses 22 instead of 21
WEEK = 5        # Sessions of the weekly feature

def past_volatility_features(var: pd.Series, t0: pd.Timestamp) -> tuple[float, float, float]:
    """
    Return the HAR features of a report, using only the sessions up to `t0 - 1`.

    Parameters
    ----------
    var : pandas.Series
        Daily variance (% squared) indexed by session date.
    t0 : pandas.Timestamp
        First tradable session of the report.

    Returns
    -------
    tuple[float, float, float]
        Log variance of the last day, log mean variance of the last week (5 sessions)
        and of the last month (22 sessions). NaN if `t0` is not a session or there
        are not enough past sessions.
    """
    nan = (np.nan, np.nan, np.nan)

    if t0 not in var.index:
        return nan

    i = var.index.get_loc(t0)

    if i < MONTH:
        return nan                                 # not enough past sessions

    last_month = var.iloc[i - MONTH : i]           # ends at t0 - 1, t0 excluded
    if last_month.isna().any():
        return nan

    vol_last_day = np.log(var.iloc[i - 1])
    vol_last_week = np.log(var.iloc[i - WEEK : i].mean())
    vol_last_month = np.log(last_month.mean())

    return vol_last_day, vol_last_week, vol_last_month