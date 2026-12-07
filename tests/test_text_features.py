"""The text features share one definition of word and only compare a report with its previous fiscal year."""
import numpy as np
import pandas as pd
import pytest

from volatility_from_text.features.text import (
    category_share, cosine_similarity_counts, text_features, tokenize,
)


def test_tokenize_lowercases_and_keeps_only_letters():
    text = "Item 1A. Risk Factors\nDemand fell 12% in 2015; Prices DON'T rise."

    assert tokenize(text) == ["demand", "fell", "in", "prices", "don", "t", "rise"]


@pytest.mark.parametrize("text", ["Item 1A. Risk Factors\nDemand may fall",        # title in one line
                                  "ITEM 1A.\nRISK FACTORS\nDemand may fall",       # title in two lines
                                  "Item 1A.\nRisk Factors.\nDemand may fall",      # with a final dot
                                  "Item 1A\nITEM 1A. RISK FACTORS\nDemand may fall"])
def test_tokenize_removes_the_title(text):
    assert tokenize(text) == ["demand", "may", "fall"]


def test_tokenize_keeps_a_real_line_that_ends_with_the_title():
    text = "Item 1A. Risk Factors\nWe describe below our risk factors\nDemand may fall"

    assert tokenize(text) == ["we", "describe", "below", "our", "risk", "factors", "demand", "may", "fall"]


def test_tokenize_keeps_a_real_line_that_starts_with_the_title():
    text = "Item 1A. Risk Factors\nRisk factors may change\nDemand may fall"

    assert tokenize(text) == ["risk", "factors", "may", "change", "demand", "may", "fall"]


def test_category_share_is_the_proportion_of_dictionary_words():
    words = {"may", "could"}

    assert category_share(["demand", "may", "fall", "could"], words) == pytest.approx(0.5)
    assert category_share(["demand", "may", "fall", "may"], words) == pytest.approx(0.5)   # repeated words count
    assert category_share(["demand", "fall"], words) == 0
    assert np.isnan(category_share([], words))                                             # no tokens


def test_similarity_is_one_with_itself_and_zero_without_common_words():
    # The title line is shared by both texts and must not count as a common word
    assert cosine_similarity_counts("Risk Factors\ndemand may fall", "Risk Factors\ndemand may fall") == pytest.approx(1.0)
    assert cosine_similarity_counts("Risk Factors\ndemand may fall", "Risk Factors\nprices rise sharply") == pytest.approx(0.0)


def test_a_report_is_only_compared_with_the_previous_fiscal_year():
    text = "Item 1A. Risk Factors\ndemand may fall and prices could rise"
    sections = pd.DataFrame({
        "cik": [1, 1, 1, 1],
        "year": [2009, 2010, 2011, 2013],                 # 2012 has no section
        "accession_number": [None, "a-2010", "a-2011", "a-2013"],   # 2009 is before the panel
        "risk_text": [text, "Item 1A of this Form 10-K.", text, text],
        "n_words": [11, 6, 11, 11],
        "has_title": [True, False, True, True],           # 2010 is not valid
    })
    panel = pd.DataFrame({"accession_number": ["a-2013", "a-2012", "a-2011", "a-2010"]})

    out = text_features(sections=sections, panel=panel, words={"may", "could"}, min_words=5)

    # One row per report of the panel, in the same order
    assert list(out["accession_number"]) == ["a-2013", "a-2012", "a-2011", "a-2010"]
    out = out.set_index("accession_number")

    # 2011 is valid but its previous year (2010) is not: it is not compared with 2009
    assert out.loc["a-2011", "valid_text"]
    assert out.loc["a-2011", "has_previous_filing"] == 0
    assert np.isnan(out.loc["a-2011", "similarity_prev"])

    # 2013 is valid but 2012 is missing: it is not compared with 2011
    assert out.loc["a-2013", "valid_text"]
    assert out.loc["a-2013", "has_previous_filing"] == 0
    assert np.isnan(out.loc["a-2013", "similarity_prev"])

    # Level features of a valid section: 7 tokens, 2 of them in the dictionary
    assert out.loc["a-2011", "log_length"] == pytest.approx(np.log(7))
    assert out.loc["a-2011", "uncertainty_share"] == pytest.approx(2 / 7)

    # Reports without valid text (2010) or without section (2012) are kept with NaN features
    for accession_number in ["a-2010", "a-2012"]:
        assert not out.loc[accession_number, "valid_text"]
        assert out.loc[accession_number, "has_previous_filing"] == 0
        assert np.isnan(out.loc[accession_number, "uncertainty_share"])
        assert np.isnan(out.loc[accession_number, "log_length"])
        assert np.isnan(out.loc[accession_number, "similarity_prev"])


def test_a_valid_previous_year_gives_the_similarity_and_the_flag():
    sections = pd.DataFrame({
        "cik": [1, 1, 2],
        "year": [2009, 2010, 2010],
        "accession_number": [None, "a-2010", "b-2010"],
        "risk_text": ["Item 1A. Risk Factors\ndemand may fall",
                      "Item 1A.\nRisk Factors\ndemand may fall",       # same words, title in two lines
                      "Item 1A. Risk Factors\nprices rise sharply"],   # another company
        "n_words": [7, 7, 7],
        "has_title": [True, True, True],
    })
    panel = pd.DataFrame({"accession_number": ["a-2010", "b-2010"]})

    out = text_features(sections=sections, panel=panel, words={"may"}, min_words=5).set_index("accession_number")

    assert out.loc["a-2010", "has_previous_filing"] == 1
    assert out.loc["a-2010", "similarity_prev"] == pytest.approx(1.0)

    # The previous year of another company (cik 1 has a 2009 section) is never used
    assert out.loc["b-2010", "has_previous_filing"] == 0
    assert np.isnan(out.loc["b-2010", "similarity_prev"])
