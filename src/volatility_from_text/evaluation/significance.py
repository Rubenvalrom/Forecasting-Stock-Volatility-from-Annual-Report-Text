import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

def newey_west_max_lags(n_periods: int, horizon: int) -> int:
    """
    Return the HAC lags: the largest of the Newey-West (1994) rule and the overlap of the target windows.

    Parameters
    ----------
    n_periods : int
        Number of periods of the series.
    horizon : int
        Periods covered by the target window.

    Returns
    -------
    int
        Number of lags of the Newey-West errors.
    """
    rule = int(np.floor(4 * (n_periods / 100) ** (2 / 9)))
    return max(rule, horizon - 1)


def diebold_mariano_test(diff: pd.Series, max_lags: int, horizon: int, alternative: str = "greater") -> tuple[float, float, float]:
    """
    Return the Diebold-Mariano test of a loss differential, with Newey-West errors and the HLN correction.

    Parameters
    ----------
    diff : pandas.Series
        Loss differential (small model - large model) of each period.
    max_lags : int
        Lags of the Newey-West errors.
    horizon : int
        Periods covered by the target window, for the HLN correction.
    alternative : str
        "greater" (the large model has a lower loss) or "two-sided".

    Returns
    -------
    tuple[float, float, float]
        HLN statistic, p-value and mean difference.
    """
    n_rows = len(diff)
    constant = np.ones(n_rows)
    dm = sm.OLS(diff, constant).fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})

    # how many standard errors is away from 0
    stat = dm.tvalues.iloc[0]

    # adjust with Harvey-Leybourne-Newbold (HLN)
    hln = np.sqrt((dm.nobs + 1 - 2 * horizon + horizon * (horizon - 1) / dm.nobs) / dm.nobs)
    stat = stat * hln

    # degrees of freedom that are left to estimate the error
    degrees_freedom = dm.df_resid

    # compare with student t distribution for p-value
    if alternative == "greater":
        p_value = stats.t.sf(stat, degrees_freedom)

    elif alternative == "two-sided":
        p_value = 2 * stats.t.sf(np.abs(stat), degrees_freedom)

    else:
        raise ValueError("alternative must be 'two-sided' or 'greater'")

    return stat, p_value, dm.params.iloc[0]


def clark_west_diff(actual: pd.Series, pred_small: pd.Series, pred_large: pd.Series) -> pd.Series:
    """
    Return the Clark-West adjusted loss differential of each report.

    Parameters
    ----------
    actual : pandas.Series
        Realized log variance.
    pred_small : pandas.Series
        Forecast of the small (nested) model.
    pred_large : pandas.Series
        Forecast of the large model.

    Returns
    -------
    pandas.Series
        Adjusted differential, positive when the large model moves towards the error of the small one.
    """
    return 2 * (actual - pred_small) * (pred_large - pred_small)


def clark_west_test(diff: pd.Series, max_lags: int) -> tuple[float, float, float]:
    """
    Return the one-sided Clark-West test of an adjusted loss differential, with Newey-West errors.

    Parameters
    ----------
    diff : pandas.Series
        Clark-West adjusted differential of each period.
    max_lags : int
        Lags of the Newey-West errors.

    Returns
    -------
    tuple[float, float, float]
        t statistic, one-sided p-value and mean adjusted differential.
    """
    n_rows = len(diff)
    constant = np.ones(n_rows)
    lr = sm.OLS(diff, constant).fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})

    # how many standard errors is away from 0
    stat = lr.tvalues.iloc[0]

    # compare with the standard normal distribution for p-value
    p_value = stats.norm.sf(stat)

    return stat, p_value, lr.params.iloc[0]

def report_level_test(diff: pd.Series, groups: pd.Series) -> tuple[float, float, float]:
    """
    Return the one-sided test of a loss differential of each report, with standard errors clustered by week.

    Parameters
    ----------
    diff : pandas.Series
        Loss differential (small model - large model) or Clark-West differential of each report.
    groups : pandas.Series
        Week of each report, the clusters of the standard errors.

    Returns
    -------
    tuple[float, float, float]
        t statistic, one-sided p-value and mean difference.
    """
    n_rows = len(diff)
    constant = np.ones(n_rows)
    fit = sm.OLS(diff, constant).fit(cov_type="cluster", cov_kwds={"groups": groups})

    # how many standard errors is away from 0
    stat = fit.tvalues.iloc[0]

    # compare with the standard normal distribution for p-value (one-sided: the large model has a lower loss)
    p_value = stats.norm.sf(stat)

    return stat, p_value, fit.params.iloc[0]