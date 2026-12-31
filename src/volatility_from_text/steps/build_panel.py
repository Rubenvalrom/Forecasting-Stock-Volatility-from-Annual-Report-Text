import argparse
from pathlib import Path

import pandas as pd
import yaml

from volatility_from_text.console import console, print_saved, print_table
from volatility_from_text.features.past_volatility import past_volatility_features
from volatility_from_text.targets.realised_volatility import garman_klass_with_overnight_jump, forward_log_variance

BRONZE = Path("data/bronze")
SILVER = Path("data/silver")
GOLD = Path("data/gold")

PRICES = BRONZE / "prices"
HAR_COLS = ["vol_last_day", "vol_last_week", "vol_last_month"]


def main(config_path):
    config = yaml.safe_load(Path(config_path).read_text())

    universe = pd.read_parquet(SILVER / "universe.parquet")
    filings = pd.read_parquet(SILVER / "filings.parquet")

    horizon = config["horizon"]

    target = f"target_{horizon}d"
    panel_cols = ["cik", "accession_number", "first_tradable_date", target] + HAR_COLS

    # The ticker is needed to find the price file of each report
    filings = filings.merge(universe[["cik", "ticker"]], on="cik", how="left")

    rows = []

    for ticker, group in filings.groupby("ticker"):
        var = garman_klass_with_overnight_jump(pd.read_parquet(PRICES / f"{ticker}.parquet"))  # once per ticker

        for f in group.itertuples(index=False):
            vol_d, vol_w, vol_m = past_volatility_features(var=var, t0=f.first_tradable_date)

            rows.append({
                target: forward_log_variance(var=var, t0=f.first_tradable_date, horizon=horizon),
                "cik": f.cik,
                "accession_number": f.accession_number,
                "first_tradable_date": f.first_tradable_date,
                "vol_last_day": vol_d,
                "vol_last_week": vol_w,
                "vol_last_month": vol_m,
            })

    panel = pd.DataFrame(rows)
    panel = panel[panel_cols]

    GOLD.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(GOLD / "panel.parquet", index=False)

    print_saved(len(panel), name="filings", path=GOLD / "panel.parquet")
    console.print()

    correlations = panel[[target] + HAR_COLS].corr()[[target]].rename_axis("Variable")
    print_table(correlations, title="Correlations with target variable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    main(parser.parse_args().config)
