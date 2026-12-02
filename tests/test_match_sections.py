import pandas as pd

from volatility_from_text.data.edgar_corpus import match_sections


def test_sections_are_matched_by_fiscal_year_and_flagged():
    corpus = pd.DataFrame({
        "filename": ["1_2008.htm", "1_2009.htm", "2_2009.htm"],
        "cik": ["1", "1", "2"],                        # text in the corpus
        "year": ["2008", "2009", "2009"],
        "section_1A": ["Item 1A. Risk Factors\nprevious year",
                       "Item 1A of this Form 10-K.\nResearch and Development",
                       "Item 1A. Risk Factors\nnot in the universe"],
    })
    filings = pd.DataFrame({
        "cik": [1],
        "accession_number": ["0000000001-10-000001"],
        "report_date": pd.to_datetime(["2009-12-31"]),   # filed in 2010 for fiscal year 2009
    })

    out = match_sections(corpus, filings).set_index(["cik", "year"])

    assert out.loc[(1, 2009), "accession_number"] == "0000000001-10-000001"
    assert pd.isna(out.loc[(1, 2008), "accession_number"])   # kept as the previous year
    assert pd.isna(out.loc[(2, 2009), "accession_number"])   # no filing for that company
    assert out.loc[(1, 2008), "has_title"]
    assert not out.loc[(1, 2009), "has_title"]               # starts at a cross-reference