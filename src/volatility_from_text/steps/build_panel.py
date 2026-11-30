import yaml
import argparse
from pathlib import Path

import pandas as pd
import numpy as np


from volatility_from_text.features.past_volatility import past_volatility_features
from volatility_from_text.targets.realised_volatility import garman_klass_with_overnight_jump, forward_log_variance


SILVER = Path("data/silver")
BRONZE = Path("data/bronze")
GOLD   = Path("data/gold")

PRICES = Path(BRONZE / "prices")

GOLD.mkdir(parents=True, exist_ok=True)

def main(config_path):
    universe = pd.read_parquet(SILVER / "universe.parquet")
    filings = pd.read_parquet(SILVER / "filings.parquet")

    config = yaml.safe_load(Path(config_path).read_text())

    HORIZON = config['horizon']

    TARGET = f"target_{HORIZON}d"
    HAR_COLS = ["vol_last_day", "vol_last_week", "vol_last_month"]
    PANEL_COLS = ["cik", "accession_number", "first_tradable_date", TARGET] + HAR_COLS


    # The ticker is needed to find the price file of each report
    filings = filings.merge(universe[["cik", "ticker"]], on="cik", how="left")

    rows = []

    for ticker, group in filings.groupby("ticker"):
        var = garman_klass_with_overnight_jump(pd.read_parquet(PRICES / f"{ticker}.parquet"))  # once per ticker

        for f in group.itertuples(index=False):
            vol_d, vol_w, vol_m = past_volatility_features(var=var, t0=f.first_tradable_date)

            rows.append({
                TARGET: forward_log_variance(var=var, t0=f.first_tradable_date, horizon=HORIZON),
                "cik": f.cik,
                "accession_number": f.accession_number,
                "first_tradable_date": f.first_tradable_date,
                "vol_last_day": vol_d,
                "vol_last_week": vol_w,
                "vol_last_month": vol_m,
            })

    panel = pd.DataFrame(rows)
    panel = panel[PANEL_COLS]

    print("Correlations with target variable:")
    print(panel[[TARGET] + HAR_COLS].corr()[TARGET])

    panel.to_parquet(GOLD / "panel.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    main(parser.parse_args().config)