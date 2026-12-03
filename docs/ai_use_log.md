# AI-Use Log

Tool: **Claude (Anthropic), model Claude Opus 5.5**, used through claude.ai.

Our professor approved the use of AI for this project, including code, because of the deadline. This log records every use, as the course policy requires. The final AI-use statement summarises it.

## Log

| Date | Who | What Claude did | What we did / checked / changed |
|---|---|---|---|
| 2026-11-26 | Ericka | Restructured the project proposal after the professor's feedback: suggested the four lifecycle classes, the feature list, the baselines, the backtest design (cutoffs 2012/2015/2018) and the 33-item keyword list; drafted the proposal wording. | *(fill in: what we rewrote, rejected or kept)* |
| 2026-11-26 | Ericka | Wrote a working guide for the project: folder layout, naming conventions, step-by-step phases. | Followed it to set up the repository. |
| 2026-11-26 | Ericka | Explained how to install Python and Git, set up the virtual environment, and fix setup errors (PowerShell script policy, Git identity). | Did the installation and setup ourselves. |
| 2026-11-26 | Ericka | Checked 5 candidate items in Google Trends for search volume. | Downloaded all 33 CSVs by hand from trends.google.com. |
| 2026-11-26 | Ericka | Wrote `src/load_data.py` and `src/plot_series.py`; helped debug the quoted-header problem in the new Google Trends CSV format. | Applied the one-line fix and ran the loader on our data. |
| 2026-11-26 | Ericka | Wrote the labelling guide (`docs/labelling_guide.md`) and refined it to v1.1 after a worked example on ballet flats; produced the ballet-flats example labels. | *(fill in)* |
| 2026-11-26 | Ericka | With the professor's approval, wrote the rest of the system and ran it on our data: `timeseries.py`, `autolabel.py`, `features.py`, `knn.py`, `baselines.py`, `evaluate_knn.py`, `cycles.py`, `rules.py`, `forecast.py`, `backtest.py`, `demo.py`, `agreement.py`, `run_all.py`; README, `docs/system_design.md`, `docs/results_summary.md`; updated the labelling guide to v1.2. | *(fill in: we ran `python -m src.run_all` and got the same numbers; we read every file and can explain it; what we changed)* |
| 2026-11-26 | Ericka | Filled in the AI-Use Declaration form from our answers. | We added our own details and signed it. |
| 2026-11-26 | Ericka | Drafted answers for the progress checkpoint. | We rewrote them in our own words and kept Jomi's original text. |
| 2026-12-03 | Ericka | After we narrowed the scope to jeans, proposed the 7 new jeans styles from general knowledge, then searched for sources and opened every page to check them (`docs/keyword_selection.md`). | We downloaded all 7 CSVs by hand. We caught that some links did not open; the broken ones were removed and every remaining link was re-checked. |
| 2026-12-04 | Ericka | Changed the code for the jeans scope (`src/config.py` item list, overlap styles, test cases, Dec 2020 main split), added `src/forecast_2026.py`, ran the full pipeline, and updated README, `docs/system_design.md`, `docs/results_summary.md` and `docs/labelling_guide.md` (v1.3). | *(fill in: we ran `python -m src.run_all` ourselves and got the same numbers)* |

## Decisions Claude made while building, that we should be able to defend

These are recorded so that our report and defense describe them correctly:

1. **Scope narrowed to 15 jeans styles** (from 33 mixed items). The 7 added styles were proposed by Claude and checked against sources afterwards. The feature set and the direction rules were kept from the 33-item version, not retuned on jeans.
2. **Labels are produced by code** (`autolabel.py`) from the written rules, not by hand for every style. Our hand labels on 5 overlap styles are used to check agreement.
3. **Seasonal items** are labelled on a 12-month average (this rule exists in the code; no jeans style triggers it).
4. **Features changed from the proposal** (`year_level`, `range_pos`, `slope36` replaced `level`, `slope3`, `accel`) because, in the 33-item version, leave-one-item-out macro-F1 rose from 0.36 to 0.45.
5. **The slope-rule baseline's thresholds** were set to their best values on the 33-item data (this flatters the baseline).
6. **Direction rules R11–R14** were set from the development cutoffs (2008–2011) only, after a first version did worse than persistence; later cutoffs were not used to choose rules.
7. **Revival rule R6** allows Declining items, not only Dormant ones.
8. **Guard rule R0** (too little data) was added after an item with an empty history produced a meaningless "Peak".
9. **Scoring:** direction compares 12-month averages (removes seasonality); a revival hit allows ±6 months.
10. **Main test:** December 2020 (learn 2004–2020, check 2021–2025), as our professor suggested, with 2015 and 2018 as extra cutoffs.

## Verification we did

*(fill in, e.g.:)*
- [ ] Ran `python -m src.run_all` on our own laptop; numbers match `docs/results_summary.md`.
- [ ] Hand-labelled the 5 overlap styles each, without looking at the rule labels; ran `python -m src.agreement`; kappa = ____ (Ericka vs rules), ____ (Jomi vs rules), ____ (Ericka vs Jomi).
- [ ] Ran the demo on at least 3 styles and one new CSV.
- [ ] Opened every reference link in `docs/keyword_selection.md` ourselves.
- [ ] Read every file in `src/`; each of us can explain `knn.py` and `rules.py` line by line.
