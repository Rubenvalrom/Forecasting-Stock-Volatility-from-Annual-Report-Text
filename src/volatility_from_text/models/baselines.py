import pandas as pd
import statsmodels.api as sm

def predict_mean(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """
    Return the mean of the target in the train set as the forecast of every test report.

    Parameters
    ----------
    train : pandas.DataFrame
        Train reports with `target_21d`.
    test : pandas.DataFrame
        Test reports.

    Returns
    -------
    pandas.Series
        Forecast of each test report, indexed as `test`.
    """
    return pd.Series(train["target_21d"].mean(), index=test.index)

def predict_ols(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], target_col: str = "target_21d") -> tuple[pd.Series, sm.regression.linear_model.RegressionResultsWrapper]:
    """
    Fit an OLS with constant on the train set and return its forecast of the test set.

    Parameters
    ----------
    train : pandas.DataFrame
        Train reports with `cols` and `target_col`.
    test : pandas.DataFrame
        Test reports with `cols`.
    cols : list[str]
        Explanatory variables.
    target_col : str
        Target variable.

    Returns
    -------
    tuple[pandas.Series, statsmodels.regression.linear_model.RegressionResultsWrapper]
        Forecast of each test report and the fitted model.
    """
    X_train = sm.add_constant(train[cols])
    y_train = train[target_col]

    model = sm.OLS(y_train, X_train).fit()

    X_test = sm.add_constant(test[cols], has_constant="add")
    X_test = X_test[X_train.columns]
    res = model.predict(X_test)
    return res, model