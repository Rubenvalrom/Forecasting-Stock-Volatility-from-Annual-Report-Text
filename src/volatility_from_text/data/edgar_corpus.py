"""EDGAR-CORPUS: Item 1A sections, read in streaming and cached per fiscal year."""
from pathlib import Path
    
import pandas as pd

REPO = "hf://datasets/eloukas/edgar-corpus"
RISK_COLS = ["cik", "year", "accession_number", "risk_text", "n_words", "has_title"]


def load_corpus_year(year: int, ciks: set[int], folder: Path) -> pd.DataFrame:
    """Item 1A sections of the given companies for one fiscal year, from the cache or streaming."""
    path = folder / f"{year}.parquet"
    # Skip if already downloaded
    if path.exists():
        return pd.read_parquet(path)

    from datasets import load_dataset # This library is big, kept here to no charge it when not needed

    # Load dataset in streaming for fast filtering
    stream = load_dataset("json", data_files=f"{REPO}/{year}/*.jsonl", split="train", streaming=True)
    # Keep only the ciks in universe (which are stored as integers)
    stream = stream.filter(lambda r: int(r["cik"]) in ciks)
    stream = stream.select_columns(["filename", "cik", "year", "section_1A"])

    # Save
    df = pd.DataFrame(list(stream))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def match_sections(corpus: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """One row per (cik, fiscal year) of the corpus, with the accession number of its filing if any.

    EDGAR-CORPUS `year` is the fiscal year, so filings are matched on report_date's year.
    Fiscal years with no filing in `filings` (the previous year of the first report) are kept
    with an empty accession number.
    """
    # Convert to integer
    corpus = corpus.astype({"cik": int, "year": int})

    # Remame `report_date` to `year` for merge and filter columns
    keys = filings.assign(year=filings["report_date"].dt.year)[["cik", "year", "accession_number"]]

    # Merge corpus and part of filings
    df = corpus.merge(keys, on=["cik", "year"], how="left")
    df = df.rename(columns={"section_1A": "risk_text"})

    # Count words
    df["n_words"] = df["risk_text"].str.split().str.len()

    # The section must start with its title
    df["has_title"] = df["risk_text"].str.strip().str[:60].str.lower().str.contains("risk factors")
    
    # Sort by cik and year
    df = df[RISK_COLS].sort_values(["cik", "year"]).reset_index(drop=True)
    return df