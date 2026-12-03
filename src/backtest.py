"""Backtest: pretend it is December 2015 / 2018 / 2020, forecast with only the data
known then, and score the forecasts against what really happened afterwards.
The main split is December 2020: learn from 2004-2020, check against 2021-2025.

At each cutoff:
  - every series is cut at the cutoff (nothing after it is used);
  - labels for training are made from the cut series, and the last 12 months
    before the cutoff are left out of training (their labels are not settled yet);
  - k-NN is trained, k is chosen by inner cross-validation, and gap statistics are
    computed from the cut series;
  - every item gets a forecast from the rule engine.

Scored against the real data after the cutoff:
  direction   'up' / 'flat' / 'down': average of the next 12 months vs the last 12
              months (+-10% counts as flat). Baseline: persistence (the last 12 months
              vs the 12 before). Cutoffs 2008-2011 were used to set the direction rules
              (development set); only 2012 onwards are reported as test results.
  revival     for items that had peaked before the cutoff: does a new peak, at least
              half as high as the last one, come after the cutoff (up to 2025-12)?
              A predicted window is a hit if that peak falls inside it (+-6 months).
              Baseline: fixed gap (window = last peak + usual gap quartiles).

Outputs (results/tables): backtest_<year>.csv, backtest_summary.csv,
  direction_all_cutoffs.csv, test_cases.csv;  figure: direction_by_cutoff.png

Run from the repo root:
    python -m src.backtest
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.baselines import direction_from_change, fixed_gap_window, persistence_direction
from src.cycles import hindsight_peaks, pooled_gap_stats
from src.forecast import forecast_item, train_classifier
from src.timeseries import all_months, label_curve, load_series

HORIZON = 12          # direction is forecast for the next 12 months
WINDOW_SLACK = 6      # a revival peak within 6 months of the window still counts as a hit
REVIVAL_MIN = 0.5     # a revival peak must be at least half as high as the previous peak


def actual_direction(x, c):
    """Average of the next 12 months vs average of the last 12 months (removes seasonality)."""
    return direction_from_change(float(np.mean(x[c + 1: c + 1 + HORIZON])),
                                 float(np.mean(x[c - 11: c + 1])))


def actual_revival(x_full, last_peak, c):
    """Month index of the first real peak after the cutoff that is a revival, or None."""
    s = label_curve(x_full)
    for p in hindsight_peaks(x_full):
        if p > c and s[p] >= REVIVAL_MIN * s[last_peak]:
            return p
    return None


def score_window(window, actual, n_months):
    """'hit' / 'miss' / 'unverifiable' / None (no prediction)."""
    if window is None:
        return None
    a, b = window
    if a > n_months - 1:
        return "unverifiable"
    if actual is not None and a - WINDOW_SLACK <= actual <= b + WINDOW_SLACK:
        return "hit"
    return "miss"


def run_cutoff(series, cutoff, months):
    c = months.index(cutoff)
    n = len(months)
    past = {s: series[s][: c + 1] for s in config.ITEMS}
    model, k = train_classifier(past)
    pooled = pooled_gap_stats(past)
    rows = []
    for slug in config.ITEMS:
        x = series[slug]
        facts, trace, _ = forecast_item(past[slug], model, pooled)
        row = {
            "cutoff": cutoff, "slug": slug, "k": k,
            "stage": facts["stage"], "confidence": round(facts["stage_confidence"], 2),
            "conclusion": facts["conclusion"], "action": facts.get("action"),
            "direction": facts.get("direction"),
            "persistence": persistence_direction(past[slug]),
            "actual_direction": actual_direction(x, c) if c + HORIZON < n else None,
            "rules_fired": " > ".join(step["rule"].split(" ")[0] for step in trace),
        }
        # revival part: only for items that had a confirmed peak before the cutoff
        row["eligible"] = facts["n_peaks"] >= 1
        win = facts.get("revival_window")
        base = None
        actual = None
        if row["eligible"]:
            actual = actual_revival(x, facts["last_peak"], c)
            if pooled:
                a, b = fixed_gap_window(facts["last_peak"], pooled["gap_q25"], pooled["gap_q75"])
                base = (int(a), int(b)) if b >= c + 1 else None   # a window in the past predicts nothing
        row.update({
            "last_peak": months[facts["last_peak"]] if facts["last_peak"] is not None else None,
            "window": _fmt(win, months), "baseline_window": _fmt(base, months),
            "actual_revival": months[actual] if actual is not None else None,
            "system_revival": score_window(win, actual, n) if row["eligible"] else None,
            "baseline_revival": score_window(base, actual, n) if row["eligible"] else None,
            "timing_error_months": (abs(actual - (win[0] + win[1]) / 2)
                                    if win and actual is not None and score_window(win, actual, n) == "hit" else None),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(win, months):
    if win is None:
        return None
    a, b = win
    name = lambda i: months[i] if i < len(months) else f"after {months[-1]}"
    return f"{name(a)}..{name(b)}"


def revival_scores(df, col):
    elig = df[df["eligible"]]
    preds = elig[elig[col].isin(["hit", "miss"])]
    hits = (elig[col] == "hit").sum()
    actual = elig["actual_revival"].notna().sum()
    return {
        "revival_predictions": int(len(preds)),
        "revival_hits": int(hits),
        "revival_precision": round(hits / len(preds), 3) if len(preds) else None,
        "actual_revivals": int(actual),
        "revival_recall": round(hits / actual, 3) if actual else None,
    }


def summary_row(df, label):
    d = df[df["actual_direction"].notna()]
    row = {"cutoff": label, "items": len(df),
           "direction_accuracy": round((d["direction"] == d["actual_direction"]).mean(), 3),
           "persistence_accuracy": round((d["persistence"] == d["actual_direction"]).mean(), 3)}
    for col, prefix in [("system_revival", "system"), ("baseline_revival", "fixed_gap")]:
        row.update({f"{prefix}_{k}": v for k, v in revival_scores(df, col).items()})
    errs = df["timing_error_months"].dropna()
    row["system_median_timing_error"] = round(float(errs.median()), 1) if len(errs) else None
    return row


def test_case_table(main):
    rows = []
    for slug, cutoff, category, what in config.TEST_CASES:
        r = main[(main["slug"] == slug) & (main["cutoff"] == cutoff)].iloc[0]
        dir_ok = r["direction"] == r["actual_direction"]
        if r["eligible"]:
            rev_ok = (r["system_revival"] == "hit") or (pd.isna(r["window"]) and pd.isna(r["actual_revival"]))
        else:
            rev_ok = None
        rows.append({"slug": slug, "cutoff": cutoff, "category": category, "tests": what,
                     "stage": r["stage"], "confidence": r["confidence"], "conclusion": r["conclusion"],
                     "forecast_direction": r["direction"], "actual_direction": r["actual_direction"],
                     "direction_correct": dir_ok, "revival_window": r["window"],
                     "actual_revival": r["actual_revival"], "revival_correct": rev_ok,
                     "rules_fired": r["rules_fired"]})
    return pd.DataFrame(rows)


def main():
    series = load_series()
    months = all_months()
    os.makedirs(config.TABLES_DIR, exist_ok=True)

    print("Main cutoffs:")
    main_frames = []
    for cutoff in config.CUTOFFS:
        df = run_cutoff(series, cutoff, months)
        df.to_csv(os.path.join(config.TABLES_DIR, f"backtest_{cutoff[:4]}.csv"), index=False)
        main_frames.append(df)
        print(f"  {cutoff}: k={df['k'].iloc[0]}")
    main_df = pd.concat(main_frames, ignore_index=True)

    summary = [summary_row(df, cutoff) for df, cutoff in zip(main_frames, config.CUTOFFS)]
    summary.append(summary_row(main_df, "all main cutoffs"))
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(config.TABLES_DIR, "backtest_summary.csv"), index=False)

    print("Extra cutoffs (direction only):")
    dir_rows = []
    for cutoff in config.DIRECTION_CUTOFFS:
        df = run_cutoff(series, cutoff, months)
        d = df[df["actual_direction"].notna()]
        if len(d):
            dir_rows.append({"cutoff": cutoff,
                             "system": round((d["direction"] == d["actual_direction"]).mean(), 3),
                             "persistence": round((d["persistence"] == d["actual_direction"]).mean(), 3),
                             "items": len(d)})
            print(f"  {cutoff}: system {dir_rows[-1]['system']:.2f}  persistence {dir_rows[-1]['persistence']:.2f}")
    dir_df = pd.DataFrame(dir_rows)
    dir_df.to_csv(os.path.join(config.TABLES_DIR, "direction_all_cutoffs.csv"), index=False)

    tests = test_case_table(main_df)
    tests.to_csv(os.path.join(config.TABLES_DIR, "test_cases.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    years = dir_df["cutoff"].str[:4]
    ax.plot(years, dir_df["system"], marker="o", label="our system")
    ax.plot(years, dir_df["persistence"], marker="s", linestyle="--", label="persistence baseline")
    ax.set_ylim(0, 1)
    ax.set_ylabel("12-month direction accuracy")
    ax.set_xlabel("cutoff (December of)")
    ax.set_title(f"Forecasting the next 12 months, {len(config.ITEMS)} jeans styles per cutoff")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "direction_by_cutoff.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("\nSummary:")
    print(summary.T.to_string(header=False))
    dir_df["set"] = np.where(dir_df["cutoff"] < "2012-12", "development", "test")
    dir_df.to_csv(os.path.join(config.TABLES_DIR, "direction_all_cutoffs.csv"), index=False)
    for name, g in dir_df.groupby("set"):
        print(f"\nDirection, {name} cutoffs ({len(g)}): system {g['system'].mean():.3f}, "
              f"persistence {g['persistence'].mean():.3f}")
    print("\nTest cases:")
    print(tests[["slug", "cutoff", "category", "stage", "forecast_direction", "actual_direction",
                 "direction_correct", "revival_correct"]].to_string(index=False))


if __name__ == "__main__":
    main()
