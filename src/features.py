"""Turn each item-month into 8 numbers that describe the shape of the curve so far.

Every feature uses ONLY the months up to and including the month being described,
so the classifier never sees the future. Every feature is a ratio to the item's own
values, so it does not matter how Google scaled the series: cutting the series at a
cutoff and re-scaling it to 0-100 gives exactly the same features.

Output: data/processed/features.csv
        slug, month, <8 features>, stage

Run from the repo root (after autolabel):
    python -m src.features
"""
import os

import numpy as np
import pandas as pd

from src import config
from src.autolabel import segments_to_months
from src.timeseries import all_months, load_series, smooth_trailing

FEATURES = ["year_level", "range_pos", "slope12", "slope36", "ratio12",
            "years_since_max", "volatility", "seasonality"]

FIRST_USABLE = 12     # need a full year of history before the first feature row


def features_at(x, t):
    """The 8 features for month index t of raw series x (uses x[0..t] only)."""
    x = np.asarray(x[: t + 1], dtype=float)
    m = smooth_trailing(x)                                    # 3-month trailing average
    y = pd.Series(x).rolling(12, min_periods=1).mean().to_numpy()   # 12-month trailing average
    top = max(m.max(), 1.0)                                   # highest level so far (floor avoids /0)
    low = m.min()                                             # lowest level so far

    # 1. this year's average vs the best yearly average so far (ignores seasonal bumps)
    year_level = y[t] / max(y[11: t + 1].max(), 1.0)
    # 2. where the current level sits between the lowest and highest level so far (0 = lowest, 1 = highest)
    range_pos = (m[t] - low) / max(top - low, 1.0)
    # 3. change per month over the last year, as a share of the best level
    slope12 = (m[t] - m[t - 12]) / top / 12
    # 4. change per month of the yearly average over the last 3 years (slow trends)
    slope36 = (y[t] - y[max(t - 36, 11)]) / top / 36
    # 5. now vs the best month of the last 12 months (1 = at this year's high)
    ratio12 = m[t] / max(m[t - 11: t + 1].max(), 1.0)
    # 6. how long ago the best month so far was, in years
    years_since_max = (t - int(np.argmax(m))) / 12
    # 7. month-to-month jumpiness over the last year
    volatility = np.std(np.diff(x[t - 12: t + 1])) / top
    # 8. seasonality: do this year's month-to-month changes repeat last year's?
    if t >= 36:
        d = np.diff(x[t - 36: t + 1])
        a, b = d[12:], d[:-12]
        seasonality = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
    else:
        seasonality = 0.0

    return [year_level, range_pos, slope12, slope36, ratio12,
            years_since_max, volatility, seasonality]


def build_features(series, labels_by_month=None, months=None):
    """Feature rows for every item and every usable month.

    series:          {slug: np.array}
    labels_by_month: optional DataFrame (slug, month, stage) to attach the label
    """
    months = months or all_months()
    lab = None
    if labels_by_month is not None:
        lab = labels_by_month.set_index(["slug", "month"])["stage"]
    rows = []
    for slug, x in series.items():
        for t in range(FIRST_USABLE, len(x)):
            row = {"slug": slug, "month": months[t]}
            row.update(dict(zip(FEATURES, features_at(x, t))))
            if lab is not None:
                row["stage"] = lab.get((slug, months[t]))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    series = load_series()
    labels = pd.read_csv(os.path.join(config.LABELS_DIR, "labels.csv"))
    by_month = segments_to_months(labels)
    df = build_features({s: series[s] for s in config.ITEMS}, by_month)
    path = os.path.join(config.PROCESSED_DIR, "features.csv")
    df.to_csv(path, index=False, float_format="%.5f")
    print(f"Saved {len(df)} feature rows ({df['slug'].nunique()} items x "
          f"{df['month'].nunique()} months) to {path}")
    print(df[FEATURES].describe().loc[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
