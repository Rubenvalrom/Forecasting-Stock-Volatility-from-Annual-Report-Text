import pandas as pd
import numpy as np

def mse(true_vol: pd.Series, pred: pd.Series) -> pd.Series:
    """
    Return the squared error of each report, on the log variance.

    Parameters
    ----------
    true_vol : pandas.Series
        Realized log variance.
    pred : pandas.Series
        Forecast log variance.

    Returns
    -------
    pandas.Series
        Squared error of each report.
    """
    loss = (true_vol - pred) ** 2
    return loss

def qlike(true_vol: pd.Series, pred: pd.Series) -> pd.Series:
    """
    Return the QLIKE loss of each report, on the variance.

    Parameters
    ----------
    true_vol : pandas.Series
        Realized log variance.
    pred : pandas.Series
        Forecast log variance.

    Returns
    -------
    pandas.Series
        QLIKE loss of each report, 0 when the forecast is perfect.
    """
    s2 = np.exp(true_vol)
    h  = np.exp(pred)
    loss = s2 / h - np.log(s2 / h) - 1
    return loss