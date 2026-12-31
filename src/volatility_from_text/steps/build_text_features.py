import argparse
from pathlib import Path

import pandas as pd
import yaml

from volatility_from_text.console import console, print_saved
from volatility_from_text.features.text import load_lm_category, text_features

SILVER = Path("data/silver")
GOLD = Path("data/gold")


def main(config_path: str) -> None:
    """
    Build the text features table of the panel reports and save it in gold.

    Parameters
    ----------
    config_path : str
        Path of the YAML config.
    """
    config = yaml.safe_load(Path(config_path).read_text())

    # Risk sections from step 4 and the panel reports from step 3
    sections = pd.read_parquet(SILVER / "risk_sections.parquet")
    panel = pd.read_parquet(GOLD / "panel.parquet")

    # Words of the dictionary category, in lowercase as the tokens
    words = load_lm_category(path=Path(config["lm_dictionary"]),
                             category=config["lm_category"])

    table = text_features(sections=sections,
                          panel=panel,
                          words=words,
                          min_words=config["min_risk_words"])

    # Sanity checks before saving
    assert len(table) == len(panel), "rows differ from the panel"
    assert table["accession_number"].is_unique, "duplicated filings"
    assert (table["has_previous_filing"] == 1).eq(table["similarity_prev"].notna()).all(), "flag without similarity"

    GOLD.mkdir(parents=True, exist_ok=True)
    table.to_parquet(GOLD / "text_features.parquet", index=False)

    print_saved(len(table), name="filings", path=GOLD / "text_features.parquet")
    console.print(f"  ({table['valid_text'].sum()} with valid text, {table['has_previous_filing'].sum()} with a previous filing)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    main(parser.parse_args().config)
