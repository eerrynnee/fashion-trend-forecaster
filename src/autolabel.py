"""Assign a lifecycle stage to every month of every item, using the rules in
docs/labelling_guide.md (v1.1). The rules are applied with hindsight: they look at
the whole curve, including months after the one being labelled.

Output: data/labels/labels.csv   (slug, start, end, stage, notes) -- one row per segment

Run from the repo root:
    python -m src.autolabel
"""
import os

import numpy as np
import pandas as pd

from src import config
from src.timeseries import (DORMANT_MIN_MONTHS, PEAK_BAND, all_months, dormant_line,
                            find_hilltops, label_curve, load_series, runs)


def label_series(x):
    """Return a list of 264 stage names for one item's raw monthly values x."""
    s = label_curve(x)
    n = len(s)
    hi = s.max()
    stages = [None] * n

    # Special case: always high and flat (never drops more than 30% from its top)
    if s.min() >= 0.7 * hi:
        return ["Peak"] * n

    # 1. Peak months around each hilltop
    for i in find_hilltops(s):
        band = PEAK_BAND * s[i]
        a = i
        while a - 1 >= 0 and s[a - 1] >= band and stages[a - 1] is None:
            a -= 1
        b = i
        while b + 1 < n and s[b + 1] >= band:
            b += 1
        for t in range(a, b + 1):
            stages[t] = "Peak"

    # 2. Dormant: 6+ months under the dormant line (not already Peak)
    line = dormant_line(s)
    for a, b in runs([(s[t] < line) and stages[t] is None for t in range(n)]):
        if b - a + 1 >= DORMANT_MIN_MONTHS:
            for t in range(a, b + 1):
                stages[t] = "Dormant"

    # 3. Fill the gaps with Rising / Declining
    for a, b in runs([st is None for st in stages]):
        prev = stages[a - 1] if a > 0 else None
        nxt = stages[b + 1] if b + 1 < n else None
        seg = s[a:b + 1]

        if nxt == "Peak" and prev != "Peak":
            fill = ["Rising"] * len(seg)
        elif prev == "Peak" and nxt != "Peak":
            # falls from the peak; if it then climbs back up before the end, split at the low point
            if nxt is None and seg[-1] > seg.min() * 1.5:
                cut = int(np.argmin(seg))
                fill = ["Declining"] * cut + ["Rising"] * (len(seg) - cut)
            else:
                fill = ["Declining"] * len(seg)
        elif prev == "Peak" and nxt == "Peak":
            cut = int(np.argmin(seg))                     # valley between two peaks
            fill = ["Declining"] * cut + ["Rising"] * (len(seg) - cut)
        elif prev == "Dormant" and nxt == "Dormant" and len(seg) < 12:
            # a short bump that never became a peak stays inside the Dormant stretch
            fill = ["Dormant"] * len(seg)
        else:
            # between Dormant / start / end with no Peak next to it:
            # up to the highest point = Rising, after it = Declining,
            # unless it ends the series still going up
            top = int(np.argmax(seg))
            if nxt is None and top == len(seg) - 1:
                fill = ["Rising"] * len(seg)
            elif prev is None and top == 0:
                fill = ["Declining"] * len(seg)
            else:
                fill = ["Rising"] * (top + 1) + ["Declining"] * (len(seg) - top - 1)
        stages[a:b + 1] = fill

    return stages


def to_segments(slug, stages, months):
    rows = []
    start = 0
    for t in range(1, len(stages) + 1):
        if t == len(stages) or stages[t] != stages[start]:
            rows.append({"slug": slug, "start": months[start], "end": months[t - 1],
                         "stage": stages[start], "notes": ""})
            start = t
    return rows


def segments_to_months(seg_df):
    """Expand a segments table into one row per (slug, month, stage)."""
    months = all_months()
    out = []
    for _, r in seg_df.iterrows():
        a, b = months.index(r["start"]), months.index(r["end"])
        for t in range(a, b + 1):
            out.append({"slug": r["slug"], "month": months[t], "stage": r["stage"]})
    return pd.DataFrame(out)


def main():
    series = load_series()
    months = all_months()
    rows = []
    for slug in config.ITEMS:
        rows += to_segments(slug, label_series(series[slug]), months)
    df = pd.DataFrame(rows)
    os.makedirs(config.LABELS_DIR, exist_ok=True)
    path = os.path.join(config.LABELS_DIR, "labels.csv")
    df.to_csv(path, index=False)

    counts = segments_to_months(df)["stage"].value_counts()
    print(f"Saved {len(df)} segments for {df['slug'].nunique()} items to {path}")
    print("Months per stage:", counts.to_dict())


if __name__ == "__main__":
    main()
