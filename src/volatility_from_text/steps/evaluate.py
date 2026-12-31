import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from arch.bootstrap import MCS

from volatility_from_text.console import console, print_saved, print_table
from volatility_from_text.evaluation.losses import mse, qlike
from volatility_from_text.evaluation.significance import (
    clark_west_diff,
    clark_west_test,
    diebold_mariano_test,
    newey_west_max_lags,
    report_level_test,
)

from volatility_from_text.evaluation.splits import target_end_date, walk_forward_split
from volatility_from_text.models.baselines import predict_mean, predict_ols

BRONZE = Path("data/bronze")
GOLD = Path("data/gold")

PRICES = BRONZE / "prices"
HAR_COLS = ["vol_last_day", "vol_last_week", "vol_last_month"]
TEXT_COLS = ["uncertainty_share_pct", "log_length", "log_text_change"]

# Columns of the saved table: the realized target and the forecast of each model
PRED_COLS = ["accession_number", "cik", "first_tradable_date", "test_year", "true_vol", "mean", "har", "har_text"]

# Diebold-Mariano. (comparison, loss): (small model, large model, weekly loss differential column)
DM_COMPARISONS = {
    ("har vs mean", "MSE"):       ("mean", "har", "diff_mse_har_mean"),
    ("har vs mean", "QLIKE"):     ("mean", "har", "diff_qlike_har_mean"),
    ("har_text vs har", "MSE"):   ("har", "har_text", "diff_mse_har_htext"),
    ("har_text vs har", "QLIKE"): ("har", "har_text", "diff_qlike_har_htext"),
}

# Clark-West, only with MSE. comparison: (small model, large model)
CW_COMPARISONS = {
    "har vs mean":     ("mean", "har"),
    "har_text vs har": ("har", "har_text"),
}


def model_table(panel: pd.DataFrame, text_features: pd.DataFrame, sessions: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
    """
    Return the modelling table: the sample shared by the three models, with the text features on their final scale.

    Parameters
    ----------
    panel : pandas.DataFrame
        Target and HAR variables of each report.
    text_features : pandas.DataFrame
        Text features of each report.
    sessions : pandas.DatetimeIndex
        Sorted trading session dates.
    horizon : int
        Number of sessions of the target window.

    Returns
    -------
    pandas.DataFrame
        One row per report, in time order, with the end of its target window.
    """
    # Join the target and HAR variables with the text features of each report
    df = panel.merge(text_features, on="accession_number")

    # Similarity 0 for the reports without a previous year
    df['similarity_prev'] = np.where(df['has_previous_filing'] == 1, df['similarity_prev'], 0)

    # Keep the reports with valid text and a previous year: same sample for the three models
    df = df[(df['has_previous_filing'] == 1) & (df["valid_text"] == True)]

    # Log of the change from the previous year (higher = larger change), clipped to avoid log(0)
    df['log_text_change'] = np.log(np.clip(1 - df['similarity_prev'], 1e-6, None))

    # Share of uncertainty words in percentage points (0.088 -> 8.8)
    df['uncertainty_share_pct'] = df['uncertainty_share'] * 100 

    # Sort the reports in time order
    df = df.sort_values('first_tradable_date').reset_index(drop=True)

    # Year of the report, by its first tradable session
    df['year'] = df['first_tradable_date'].dt.year

    # Last session of the target window, needed for the purge of the splits
    target_ends = []
    for first_tradable_date in df["first_tradable_date"]:
        target_ends.append(target_end_date(first_tradable_date=first_tradable_date, sessions=sessions, horizon=horizon))
    df['target_end'] = target_ends

    return df

def walk_forward_predictions(df: pd.DataFrame, test_years: list[int]) -> pd.DataFrame:
    """
    Return the forecasts of the three models for the reports of each test year.

    Parameters
    ----------
    df : pandas.DataFrame
        Modelling table from `model_table`.
    test_years : list[int]
        Test years, one split per year.

    Returns
    -------
    pandas.DataFrame
        One row per test report, with the realized target and the forecast of each model.
    """
    list_year_preds = []

    for year in test_years:
        train_mask, test_mask = walk_forward_split(df=df, year=year)
        train, test = df[train_mask], df[test_mask]

        mean_pred = predict_mean(train=train, test=test)
        har_pred, _ = predict_ols(train=train, test=test, cols=HAR_COLS)
        har_text_pred, _ = predict_ols(train=train, test=test, cols=HAR_COLS + TEXT_COLS)

        year_preds = test.copy()
        year_preds = year_preds.rename(columns={"target_21d": "true_vol"})
        year_preds = year_preds[["accession_number","cik","first_tradable_date", "true_vol"]]

        year_preds["test_year"] = year
        year_preds['mean'] = mean_pred
        year_preds['har'] = har_pred
        year_preds['har_text'] = har_text_pred

        list_year_preds.append(year_preds)

    predictions = pd.concat(list_year_preds, ignore_index=True)

    return predictions

def mcs_pvalues(losses: pd.DataFrame, block_size: int, mcs: dict[str, float]) -> pd.DataFrame:
    """
    Return the Model Confidence Set p-value of each model, with both losses.

    Parameters
    ----------
    losses : pandas.DataFrame
        Losses of each model in time order, one row per period or report.
    block_size : int
        Rows of each block of the bootstrap.
    mcs : dict[str, float]
        Settings of the MCS: `size`, `reps` and `seed`.

    Returns
    -------
    pandas.DataFrame
        One row per model and one column per loss.
    """
    pvalues = {}
    for loss in ["MSE", "QLIKE"]:
        model_losses = losses[[f"{loss.lower()}_mean", f"{loss.lower()}_har", f"{loss.lower()}_har_text"]]
        model_losses.columns = ["mean", "har", "har_text"]

        model_set = MCS(losses=model_losses, block_size=block_size, **mcs)
        model_set.compute()
        pvalues[loss] = model_set.pvalues["Pvalue"]

    return pd.DataFrame(pvalues)

def significance_tables(predictions: pd.DataFrame, horizon_weeks: int, mcs: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute the losses of the forecasts and return the tables of the significance tests, by week and per report.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Forecasts from `walk_forward_predictions` (the loss columns are added to it).
    horizon_weeks : int
        Weeks covered by the target window.
    mcs : dict[str, float]
        Settings of the MCS: `size`, `reps` and `seed`.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]
        Diebold-Mariano, Clark-West and Model Confidence Set tables.
    """
    predictions["mse_har_text"] = mse(predictions["true_vol"], predictions["har_text"])
    predictions["mse_har"] =      mse(predictions["true_vol"], predictions["har"])
    predictions["mse_mean"] =     mse(predictions["true_vol"], predictions["mean"])

    predictions["qlike_har_text"] = qlike(predictions["true_vol"], predictions["har_text"])
    predictions["qlike_har"] =      qlike(predictions["true_vol"], predictions["har"])
    predictions["qlike_mean"] =     qlike(predictions["true_vol"], predictions["mean"])

    week_predictions = predictions.drop(columns=["accession_number", "cik"]).copy()
    week_predictions['week'] = week_predictions['first_tradable_date'].dt.to_period("W")
    week_predictions = week_predictions.drop(columns=['first_tradable_date'])
    week_predictions = week_predictions.groupby('week').mean()

    week_predictions["diff_mse_har_mean"]    = week_predictions["mse_mean"]  - week_predictions["mse_har"]
    week_predictions["diff_qlike_har_mean"]  = week_predictions["qlike_mean"] - week_predictions["qlike_har"]

    week_predictions["diff_mse_har_htext"]   = week_predictions["mse_har"]   - week_predictions["mse_har_text"]
    week_predictions["diff_qlike_har_htext"] = week_predictions["qlike_har"] - week_predictions["qlike_har_text"]

    # Week of each report: to average by week and as clusters of the report-level tests
    weeks = predictions["first_tradable_date"].dt.to_period("W")

    # By week: one row per week, Newey-West errors
    n_weeks = len(week_predictions)
    max_lags = newey_west_max_lags(n_weeks, horizon_weeks)

    week_dm_rows = []
    for (comparison, loss), (_, _, week_diff) in DM_COMPARISONS.items():
        stat, p_value, mean = diebold_mariano_test(diff=week_predictions[week_diff], max_lags=max_lags, horizon=horizon_weeks)
        week_dm_rows.append({"Comparison": comparison, "Loss": loss, "Mean difference": mean, "t": stat, "p": p_value})

    week_cw_rows = []
    for comparison, (small, large) in CW_COMPARISONS.items():
        cw_diff = clark_west_diff(actual=predictions["true_vol"], pred_small=predictions[small], pred_large=predictions[large])
        stat, p_value, mean = clark_west_test(diff=cw_diff.groupby(weeks).mean(), max_lags=max_lags)
        week_cw_rows.append({"Comparison": comparison, "Mean CW": mean, "t": stat, "p": p_value})

    week_dm = pd.DataFrame(week_dm_rows).set_index(["Comparison", "Loss"])
    week_cw = pd.DataFrame(week_cw_rows).set_index("Comparison")
    week_mcs = mcs_pvalues(week_predictions, block_size=horizon_weeks, mcs=mcs)

    # Per report: one row per report, errors clustered by week
    week_groups = weeks.astype(str)

    report_dm_rows = []
    for (comparison, loss), (small, large, _) in DM_COMPARISONS.items():
        diff = predictions[f"{loss.lower()}_{small}"] - predictions[f"{loss.lower()}_{large}"]
        stat, p_value, mean = report_level_test(diff=diff, groups=week_groups)
        report_dm_rows.append({"Comparison": comparison, "Loss": loss, "Mean difference": mean, "t": stat, "p": p_value})

    report_cw_rows = []
    for comparison, (small, large) in CW_COMPARISONS.items():
        # Same differential as by week: calculated twice in exchange for readability (each block stands on its own)
        cw_diff = clark_west_diff(actual=predictions["true_vol"], pred_small=predictions[small], pred_large=predictions[large])
        stat, p_value, mean = report_level_test(diff=cw_diff, groups=week_groups)
        report_cw_rows.append({"Comparison": comparison, "Mean CW": mean, "t": stat, "p": p_value})

    report_dm = pd.DataFrame(report_dm_rows).set_index(["Comparison", "Loss"])
    report_cw = pd.DataFrame(report_cw_rows).set_index("Comparison")

    # Same block length as by week, measured in reports. The bootstrap needs the reports in time order
    report_block = max(1, round(horizon_weeks * len(predictions) / n_weeks))
    predictions_by_date = predictions.sort_values("first_tradable_date").reset_index(drop=True)
    report_mcs = mcs_pvalues(predictions_by_date, block_size=report_block, mcs=mcs)

    # Join both versions
    dm_table = week_dm.add_suffix(" (week)").join(report_dm.add_suffix(" (report)"))
    cw_table = week_cw.add_suffix(" (week)").join(report_cw.add_suffix(" (report)"))
    mcs_table = week_mcs.add_suffix(" (week)").join(report_mcs.add_suffix(" (report)"))

    return dm_table, cw_table, mcs_table


def main(config_path: str) -> None:
    config = yaml.safe_load(Path(config_path).read_text())

    horizon = config["horizon"]
    horizon_weeks = max(1, round(horizon / 5))  # weeks covered by the target window
    test_years = config["test_years"]
    market_ticker = pd.read_parquet(BRONZE / "prices" / f"{config['market_ticker']}.parquet")

    # Normalize as a precaution (dates to timestamps at 00:00:00)
    sessions = market_ticker.index.normalize()

    # Target and HAR variables from step 3 and text features from step 5
    panel = pd.read_parquet(GOLD / "panel.parquet")
    text_features = pd.read_parquet(GOLD / "text_features.parquet")

  
    table = model_table(panel, text_features, sessions, horizon)

    # Forecasts of the three models for each test report
    predictions = walk_forward_predictions(table, test_years)

    assert predictions["accession_number"].is_unique, "duplicated reports"
    assert predictions[PRED_COLS].notna().all().all(), "missing forecasts"

    # Diebold-Mariano, Clark-West and Model Confidence Set, by week and per report
    dm_table, cw_table, mcs_table = significance_tables(predictions, horizon_weeks, config["mcs"])

    GOLD.mkdir(parents=True, exist_ok=True)
    predictions[PRED_COLS].to_parquet(GOLD / "predictions.parquet", index=False)

    console.print()
    print_saved(len(predictions), name="predictions", path=GOLD / "predictions.parquet")
    console.print()
    print_table(dm_table, title="Diebold-Mariano")
    console.print()
    print_table(cw_table, title="Clark-West (MSE)")
    console.print()
    print_table(mcs_table, title="Model Confidence Set p-values")

    dm_table.to_csv(GOLD / "diebold_mariano.csv")
    cw_table.to_csv(GOLD / "clark_west.csv")
    mcs_table.to_csv(GOLD / "mcs.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    main(parser.parse_args().config)