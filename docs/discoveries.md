# Pilot discoveries

## Findings
The `Z` in the `acceptanceDateTime` field of filings is true UTC, verified against the filing header (Apple 2015: `20:31Z` in the API, `16:31` New York time in the header).

77% of the reports (232 of 300) have a first tradable date later than their `filingDate`, so `filingDate` cannot be used to align filings with prices. The cause is every report accepted between 09:30 and 17:30: 29% were accepted during the session, and the rest after the 16:00 close but before 17:30, when EDGAR still gives the same-day filing date.

`filings.recent` only holds the latest ~1,000 submissions of a company; older ones are in the files listed under `filings.files`.

The ticker `BK` (Bank of New York Mellon) changed to `BNY`: the SEC file only lists current tickers. One `CIK` can have more than one ticker.

All 45 candidates pass every filter: the list was built from companies that exist today, so it has survivorship bias by construction.

EDGAR-CORPUS year is the fiscal year (verified with JPMorgan), so sections are matched on report_date's year, fiscal year 2008 is needed as the previous year of the first reports.

47 of the 300 filings (16%) have no usable Item 1A text (33 empty, 12 "incorporated by reference", 2 with out "risk factor" title), 38 of them financials. 

No section has between 49 and 2,284 words: the empty and "incorporated by reference" ones have at most 48, and the rest at least 2,285.

MS (5 years) and EXC (6 years) have empty Item 1A: the rows exist in EDGAR-CORPUS but the section is empty. The years in between are valid, but each of them loses its previous year.

Some EDGAR-CORPUS sections start at a cross-reference to Item 1A inside Item 1 (Intel 2008-2010), so they hold the end of Item 1 followed, probably, by the real Item 1A. They could be recovered by cutting at the "Risk Factors" heading; in the pilot they are marked as unusable.

HAR + text has a lower loss than the HAR in all 5 test years, with MSE and QLIKE, but the gap is small (MSE 0.261 against 0.272).

The HAR halves the loss of the historical mean and beats it with every test, so the evaluation setup works.

The gain of the text is zero in the 90 reports that share their week with other reports. It comes from the 30 reports alone in their week (5 of them filed in February or March), 27 of them from technology companies whose fiscal year does not end in December.

The weekly average gives each of those 30 reports the weight of a whole week, so they hold almost the whole weekly result (0.0327 of 0.0328 with MSE).

Per report, the gain of the text is a third of the weekly one, and Diebold-Mariano with MSE is no longer significant (p = 0.088) however with QLIKE (p = 0.030) and Clark-West (p = 0.020) it is still significant.

The coefficient of `uncertainty_share_pct` is significant but negative, the opposite of the expected sign.

7 of the 10 largest misses are reports filed outside February and March (QCOM, ORCL, MSFT). The text barely moves those forecasts.

The purge removes no report in the pilot: there are no reports in January, and the window of the last December report (HPQ) ends before the first test report in February.

The positive result of the text depends on one company: QCOM gives about 90% of the net gain, DTE adds another 52%, and other companies take away about 42%. Without the 5 QCOM reports no test of the text is significant, weekly or per report.

The pilot has little power: 120 test reports in 45 weeks, 30 of them with a single report.

The MCS per report with MSE depends on the block length: the HAR is out with blocks of 11 reports (p = 0.033), but with blocks of 8 (first run) p = 0.054 and it would stay in a 95% set.

The lowest similarity scores are due to changes in the writing style, where they change from "we" to the third person.

## Bottlenecks
With 45 companies, `build_universe.py` takes about 3 minutes the first time (SEC rate limit); with 300 it will take around 20. Later runs read from the cache.

`first_tradable_date` is computed one filing at a time; it should be vectorised for ~3,000 filings.

Yahoo adjusted prices change over time, so they must be frozen before any result is final.

No access to CRSP/WRDS through the university, Yahoo does not guarantee access to delisted companies; therefore introducing survivorship bias.

Downloading one year of EDGAR-CORPUS filtered for pilot in streaming, takes about 1 min 13 s (14 min 31 s for the 12 years, 2008-2019).

## Decisions
`CIK` is the id of every table, since it is unique for each company. Tickers are joined from ticker to `CIK`.

A report accepted during the session is assigned to the next one. It is conservative: for those reports the target misses the same-day reaction.

Only `10-K` forms are used; amendments (`10-K/A`) and transition reports (`10-KT`) are excluded.

Because all 45 companies survived the filters, 30 of them (10 per sector) were chosen at random with a fixed seed.

EDGAR-CORPUS starts at fiscal year 2008 so every first report has a previous year for the text-change features.

The earnings release (8-K) is not included in the baselines. It is left as a possible robustness check for a later stage.

Reports with valid text but no valid previous year are dropped, in the pilot (11) and in the full universe, for all models. Filling similarity_prev with a constant plus a flag would let those rows affect the other coefficients without controlling for the text change, and in the ridge model the fill value itself would change the forecasts. The number of dropped reports is reported by sector and year.

Use GARCH(1,1) and create a custom one for Garman-Klass with night jump for the full universe.

A risk section is valid if it has at least 200 words and the "Risk Factors" title in its first 60 characters.

The title is removed whether it has 1 or 2 lines.

`similarity_prev` is the cosine similarity of word counts, not of TF-IDF. TF-IDF weights depend on how many documents contain each word, so fitting them would use the reports of the test years; word counts only need the two texts of each pair, as in Lazy Prices (Cohen, Malloy and Nguyen, 2020).

The three models are compared on the same 242 reports (valid text and previous year), so the gain of the text is not mixed with a change of sample.

`has_previous_filing` does not enter the model: once the reports without a previous year are dropped, it is 1 in every row.

`similarity_prev` enters as the log of the change (`log_text_change`) because its values are compressed near 1 (median 0.998). `uncertainty_share` enters in percentage points, so its coefficient is easier to read.

In the pilot only `uncertainty_share` will be used, other variables like "positive" will be excluded.

The train set of each test year only holds reports whose target window ends before the first test report.

The main version of the tests is per report, with errors clustered by week (or Driscoll-Kraay), so every report has the same weight. The weekly version is kept as a robustness check.

Out of scope: LightGBM (too few reports and features for a non-linear model, and tuning inside every split) and Realized GARCH (the Garman-Klass GARCH already covers the comparison with the HAR).

Test years are fixed: from 2015 to 2019.

The target window counts as 4 weeks (rounding 21 sessions / 5) . The same value sets the HLN correction, the Newey-West lags (at least 4 − 1 = 3, the same as the Newey-West rule) and the blocks of the Model Confidence Set (90% confidence). A first run mixed 5 weeks for the tests and blocks of 3 for the MCS; it was unified after seeing the results.

## Open questions

Unusable Item 1A sections could be partly recovered in the full universe: cutting at the "Risk Factors" heading when it is inside the text, or re-extracting the section from the original 10-K with EDGAR-CRAWLER. Each unusable section costs its own report and the change features of the next one.

Negative and Positive variables of the LM-dict for full universe

Add `target_21d_prev` and `vol_last_month_prev` to the full universe models. Gives context to `similarity_prev` of what happened with the last year report.

Remove common stopwords (e.g: the, of, and, to) for full universe, only to calculate `similarity_prev`. The list of words will be decided after finishing the pilot.

Choose between errors clustered by week and Driscoll-Kraay before looking at the full universe results. Driscoll-Kraay also covers the overlap of the target windows between consecutive weeks.

Break down the full universe results by sector and filing season, and repeat them without the company with the largest gain.

Check whether the negative sign of `uncertainty_share_pct` comes from generic words: "may", "could", "risk" and "risks" are 74% of the uncertainty words found.

## Next steps
Create a function to solve the problem of a `CIK` having multiple `tickers` since yahoo finance will proably only accept one of them.

Evaluation moved from the notebook to the package with its tests, and an `evaluate` step in the Makefile.

Full universe

Log each run in MLflow (configuration, metrics and results table) in the full universe.