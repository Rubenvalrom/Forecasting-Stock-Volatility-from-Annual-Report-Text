import numpy as np
import pandas as pd

def target_end_date(first_tradable_date: str | pd.Timestamp, sessions: pd.DatetimeIndex = sessions, horizon: int = HORIZON) -> np.datetime64:
    """
    Return the last session of the target window that starts at `first_tradable_date`.

    Parameters
    ----------
    first_tradable_date : str or pandas.Timestamp
        First tradable session of the report (first day of the target window).
    sessions : pandas.DatetimeIndex
        Sorted trading session dates.
    horizon : int
        Number of sessions of the target window.

    Returns
    -------
    numpy.datetime64
        Session number `horizon` counting from `first_tradable_date` (included).
    """
    position_first_tradable_date = sessions.get_indexer([first_tradable_date])
    assert position_first_tradable_date != -1
    position_target_date = position_first_tradable_date + horizon - 1
    target_date = sessions[position_target_date]

    return target_date.values[0]

def walk_forward_split(df: pd.DataFrame, year: int) -> tuple[pd.Series, pd.Series]:
    """
    Return the train and test masks of one test year, with the purge applied.

    Parameters
    ----------
    df : pandas.DataFrame
        Modelling table with `first_tradable_date` and `target_end`.
    year : int
        Test year.

    Returns
    -------
    tuple[pandas.Series, pandas.Series]
        Boolean train mask (target window ends before the first test session) and test mask.
    """
    test = df["first_tradable_date"].dt.year == year                 # one year, by t0
    test_start = df.loc[test, "first_tradable_date"].min()
    train = df["target_end"] < test_start                            # purge included
    return train, test