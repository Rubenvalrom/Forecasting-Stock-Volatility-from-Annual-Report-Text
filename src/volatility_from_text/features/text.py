"""Text features of the risk sections (Item 1A): length, dictionary share and similarity with the previous year."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TITLE_LINE = r"(item 1a\W*)?risk factors\W*"   # a line that only holds the title


def tokenize(text: str) -> list[str]:
    """
    Return the lowercase words of a risk section, without its title.

    Parameters
    ----------
    text : str
        Risk section text, with the title in the first line or in the first two.

    Returns
    -------
    list[str]
        Sequences of letters of the text, in order.
    """
    # Lowercase
    text = text.lower()
    # Remove Risk title (first line)
    text = text.partition("\n")[2]

    # Remove the second line too if it still holds the title ("Risk Factors" with or without "Item 1A")
    if re.fullmatch(TITLE_LINE, text.partition("\n")[0].strip()):
        text = text.partition("\n")[2]
    # Keep only letters
    text = re.findall(r"[a-z]+", text)
    return text


def load_lm_category(path: Path, category: str) -> set[str]:
    """
    Return the words of one category of the Loughran-McDonald dictionary, in lowercase.

    Parameters
    ----------
    path : pathlib.Path
        CSV of the Loughran-McDonald Master Dictionary.
    category : str
        Name of the category column (e.g. "Uncertainty").

    Returns
    -------
    set[str]
        Lowercase words of the category, as the tokens.
    """
    lm_dict = pd.read_csv(path, keep_default_na=False) # A word went missing with the default null arg

    # The value of a category column is not a 0/1 flag but a year, so the words are selected with `> 0`
    words = set(lm_dict.loc[lm_dict[category] > 0, "Word"].str.lower())
    return words


def category_share(tokens: list[str], words: set[str]) -> float:
    """
    Return the share of the tokens of a section that belong to `words`.

    Parameters
    ----------
    tokens : list[str]
        Tokens of one section.
    words : set[str]
        Lowercase words of a dictionary category.

    Returns
    -------
    float
        Share of the section, NaN if it has no tokens.
    """
    if tokens:
        return sum(1 for token in tokens if token in words) / len(tokens)
    else:
        return np.nan


def cosine_similarity_counts(text_a: str, text_b: str) -> float:
    """
    Return the cosine similarity between the word counts of two risk sections.

    Parameters
    ----------
    text_a : str
        Risk section text, with the title in the first line.
    text_b : str
        Risk section text to compare with.

    Returns
    -------
    float
        Cosine similarity, between 0 (no word in common) and 1 (same word proportions).
    """
    X = CountVectorizer(analyzer=tokenize).fit_transform([text_a, text_b])
    cos_similarity = cosine_similarity(X[0], X[1])

    return cos_similarity[0,0]  # It only has one value and 2 dimensions [[n]]


def text_features(sections: pd.DataFrame, panel: pd.DataFrame, words: set[str], min_words: int) -> pd.DataFrame:
    """
    Return the text features of each report of the panel.

    Parameters
    ----------
    sections : pandas.DataFrame
        Risk sections, one row per (cik, fiscal year).
    panel : pandas.DataFrame
        Panel of reports, one row per accession number.
    words : set[str]
        Lowercase words of the uncertainty category of the dictionary.
    min_words : int
        Minimum number of words of a usable section.

    Returns
    -------
    pandas.DataFrame
        One row per report of the panel, with NaN features if it has no valid text.
    """
    # A section is usable with at least `min_words` words and the "Risk Factors" title at its start
    valid = (sections["n_words"] >= min_words) & sections["has_title"]

    # Keep only the usable sections
    valid_sections = sections[valid].copy()

    valid_sections["tokens"] = [tokenize(risk_text) for risk_text in valid_sections["risk_text"]]

    # Level features: they describe the section itself
    valid_sections["log_length"] = np.log(valid_sections["tokens"].str.len())
    valid_sections["uncertainty_share"] = valid_sections["tokens"].map(
        lambda tokens: category_share(tokens=tokens, words=words)
    )

    # The previous year is looked up by `year - 1`, not by taking the previous row:
    # if a year is missing, the report would be compared with the one of two years before
    valid_sections["prev_year"] = valid_sections["year"] - 1

    pairs = valid_sections.merge(
        valid_sections[["cik", "year", "risk_text"]],
        left_on=["cik", "prev_year"], right_on=["cik", "year"],
        how="left", suffixes=("", "_prev"))

    pairs = pairs.drop(columns=["year_prev", "prev_year"])

    cosine_similarities = []

    for a, b in zip(pairs["risk_text"], pairs["risk_text_prev"]):
        # Calculate cosine similarity only if risk_text_prev contains text instead of null
        if isinstance(b, str):
            cosine_similarities.append(cosine_similarity_counts(text_a=a, text_b=b))
        else:
            cosine_similarities.append(np.nan)

    pairs["similarity_prev"] = cosine_similarities
    pairs["has_previous_filing"] = np.where(pairs["risk_text_prev"].isna(), 0, 1)

    # Everything is joined at the level of the panel reports
    features = ["accession_number", "uncertainty_share", "log_length", "similarity_prev", "has_previous_filing"]
    text_features = panel[["accession_number"]].merge(pairs[features], on="accession_number", how="left")

    # Reports without valid text have no features after the left join
    text_features["valid_text"] = text_features["uncertainty_share"].notna()

    # A report without valid text has no previous filing to compare with either
    text_features["has_previous_filing"] = text_features["has_previous_filing"].fillna(0).astype(int)

    return text_features
