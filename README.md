# Fashion Trend Cycle Forecaster: Jeans Styles

CMSC 170 final project: Cabañero, Jomi Arielle A. and Torreon, Ericka Gwynne (CD-2L)

Do jeans styles rise, fade and come back, and can a system tell where a style is in that cycle and where it is heading? This system answers that for **15 jeans styles** using monthly Google Trends data from January 2004 to December 2025.

It combines two course areas:

- **Pattern recognition (core technique):** a k-nearest-neighbours classifier written with numpy only (`src/knn.py`). It names a style's lifecycle stage (Rising, Peak, Declining, Dormant) from the shape of its curve so far.
- **Expert system:** a forward-chaining rule base (`src/rules.py`). It combines the classifier's stage with cycle facts (past peaks, usual gap between peaks, recent trend) and produces a 12-month direction, an expected revival window, a business action, and the list of rules that fired as its explanation.

See `docs/system_design.md` for how each part works, `docs/results_summary.md` for the results.

## Setup

Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Mac/Linux)
pip install -r requirements.txt
```

## Reproduce every result

From the repo root:

```
python -m src.run_all
```

This takes under a minute and recreates everything in `data/processed/`, `data/labels/labels.csv`, `results/tables/` and `results/figures/` from the 15 raw CSVs in `data/raw/`. Random choices use the seed in `src/config.py` (`SEED = 170`), so results are identical on every run.

Each step can also be run on its own, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Load raw CSVs | `python -m src.load_data` | `data/processed/series.csv` |
| 2. Label stages | `python -m src.autolabel` | `data/labels/labels.csv` |
| 3. Plot curves | `python -m src.plot_series` | `results/figures/series_<style>.png`, `all_items_grid.png` |
| 4. Features | `python -m src.features` | `data/processed/features.csv` |
| 5. Evaluate k-NN | `python -m src.evaluate_knn` | `results/tables/knn_*.csv`, `results/figures/confusion_*.png` |
| 6. Cycle analysis | `python -m src.cycles` | `results/tables/peaks.csv`, `revival_gaps.csv`, `results/figures/gap_distribution.png` |
| 7. Backtest | `python -m src.backtest` | `results/tables/backtest_*.csv`, `direction_all_cutoffs.csv`, `test_cases.csv` |
| 8. Forecast 2026 | `python -m src.forecast_2026` | `results/tables/forecast_2026.csv` |
| 9. Label agreement | `python -m src.agreement` | `results/tables/label_agreement.csv` (needs hand labels in `data/labels/`) |

The main test is the **December 2020 split**: the system learns only from 2004–2020 and is checked against what really happened in 2021–2025. Cutoffs in December 2015 and 2018 add more test forecasts.

## Demo

```
python -m src.demo flare_jeans --cutoff 2020-12       pretend it is Dec 2020, then compare with what happened
python -m src.demo wide_leg_jeans                     forecast from the latest data (Dec 2025)
python -m src.demo --csv path/to/any_new_style.csv    a new Google Trends CSV (e.g. a style from the audience)
```

The demo trains the classifier on the other styles only (never on the style being forecast). It prints the stage, the five most similar months of other styles, the cycle facts, every rule that fired and why, the forecast, and (for past cutoffs) what really happened. It also saves a chart to `results/figures/demo_<style>_<cutoff>.png`.

To demo a new style: on trends.google.com, search one term, set Worldwide, custom range 01/01/2004 to 12/31/2025, All categories, Web Search, download the CSV, and pass its path with `--csv`.

## Repository layout

```
data/raw/               15 Google Trends CSVs, downloaded by hand (see data/raw/SOURCES.md)
data/archive_33_items/  unused CSVs from the first, broader version of the project
data/processed/         series.csv, features.csv (generated)
data/labels/            labels.csv (generated) + hand-labelled overlap files
docs/                   design, keyword selection, labelling guide, results, logs, AI-use log
src/                    all code (see the table above)
results/tables/         every score and output table (generated)
results/figures/        every chart (generated)
```

## Data source

Google Trends (trends.google.com): monthly interest, worldwide, all categories, web search, January 2004 to December 2025, one search term per download. Values are relative (0–100, each style scaled to its own maximum), not absolute search counts.

## Contribution Log

| Member | Contributions |
|---|---|
| Jomi Cabanero | Downloaded csv data from Google Trends, hand-labelling overlap styles from the charts using the written rule guide, running, checking, and debugging the system pipeline for inconsistencies: namely the agreement.py, autolabel.py and load_data.py, helped with the drafting the k-NN architecture and rules of the labelling, lead the short report by writing the outline draft, and finalized content |
| Ericka Torreon | Lead the coding: by initializing the environment and data collection, wrote the main k-NN algorithm and ruleset, wrote the forecaster algorithm and other helper module: backtest.py, cycles.py, demo,py, evalut_knn.py, features.py, plot_series.py.  Downloaded csv data from Google Trends, hand-labelled overlap styles from the charts using the written rule guide, wrote the conclusion and data tables in short report and checked for inconsistencies |