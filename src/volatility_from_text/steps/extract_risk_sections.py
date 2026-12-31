import argparse
from pathlib import Path

import pandas as pd
import yaml

from volatility_from_text.console import print_saved
from volatility_from_text.data.edgar_corpus import load_corpus_year, match_sections

BRONZE = Path("data/bronze")
SILVER = Path("data/silver")
CORPUS = Path(BRONZE / "edgar_corpus")

def main(config_path):
    config = yaml.safe_load(Path(config_path).read_text())

    # Companies selected in step 1 and their 10-K filings from step 2
    universe = pd.read_parquet(SILVER / "universe.parquet")
    filings = pd.read_parquet(SILVER / "filings.parquet")

    # Fiscal years of the corpus, starting one year before the first filing:
    # the text features compare each report with the previous one
    years = range(config["corpus_start_year"], config["corpus_end_year"] + 1)  # range(n, m) goes from n to m-1

    # Item 1A sections of the universe (streamed from EDGAR-CORPUS only the first time)
    corpus_years = []

    for year in years:
        corpus_years.append(load_corpus_year(year=year, ciks=set(universe["cik"]), folder=CORPUS))
    
    corpus = pd.concat(corpus_years, ignore_index=True)
            
    # One row per (cik, fiscal year), with the accession number of its filing if any
    sections = match_sections(corpus=corpus, filings=filings)

    # Sanity checks before saving
    assert not sections.duplicated(["cik", "year"]).any(), "duplicated sections"
    assert sections["accession_number"].dropna().is_unique, "filing matched twice"
    assert sections["accession_number"].notna().sum() == len(filings), "some filings have no section"

    # All sections are saved: the `min_risk_words` filter is applied later
    sections.to_parquet(SILVER / "risk_sections.parquet", index=False)

    print_saved(len(sections), name="sections", path=SILVER / "risk_sections.parquet")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    main(parser.parse_args().config)
