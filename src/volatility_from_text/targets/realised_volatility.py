import numpy as np
import pandas as pd

def garman_klass_with_overnight_jump(prices: pd.DataFrame) -> pd.Series:
    """
    Return the daily variance (Garman-Klass + overnight jump) in % squared.

    Parameters
    ----------
    prices : pandas.DataFrame
        Adjusted daily OHLC prices indexed by date (columns Open, High, Low, Close).

    Returns
    -------
    pandas.Series
        Daily variance in % squared. The first day is NaN: it has no previous close.
    """
    log_hl = np.log(prices["High"] / prices["Low"])
    log_co = np.log(prices["Close"] / prices["Open"])

    gk = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2          # Garman-Klass (open to close)
    jump = np.log(prices["Open"] / prices["Close"].shift(1)) ** 2   # close(t-1) to open(t), NaN on the first day

    return 10_000 * (gk + jump)                                     # variance in % squared


HORIZON = 21

def forward_log_variance(var: pd.Series, t0: pd.Timestamp, horizon: int = HORIZON) -> float:
    """
    Return the log of the mean daily variance over the `horizon` sessions starting at `t0` (included).

    Parameters
    ----------
    var : pandas.Series
        Daily variance (% squared) indexed by session date.
    t0 : pandas.Timestamp
        First tradable session of the report.
    horizon : int
        Number of sessions of the window.

    Returns
    -------
    float
        Log mean variance, or NaN if `t0` is not a session or the window is incomplete.
    """
    if t0 not in var.index:
        return np.nan

    i = var.index.get_loc(t0)
    window = var.iloc[i : i + horizon]   # t0 included

    # Don't compute if the window has null values or is shorter than the horizon
    if len(window) < horizon or window.isna().any():
        return np.nan                   

    mean_varianze = np.log(window.mean())

    return mean_varianze