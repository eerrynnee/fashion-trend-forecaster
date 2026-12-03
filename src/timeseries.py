"""Small helpers shared by the labelling, feature and cycle code.

All series are 1-D numpy arrays of monthly Google Trends values, index 0 = 2004-01.
"""
import os

import numpy as np
import pandas as pd

from src import config

# Labelling-guide constants (docs/labelling_guide.md)
DORMANT_FRACTION = 0.25   # dormant line = lowest + 25% of (highest - lowest)
DORMANT_MIN_MONTHS = 6    # a Dormant stretch must last at least this long
PEAK_WINDOW = 18          # a hilltop is the highest point within +-18 months
PEAK_RISE_RATIO = 1.5     # ... and at least 1.5x the lowest point in the 2 years before it
PEAK_LOOKBACK = 24
PEAK_BAND = 0.90          # Peak months = within 10% of the hilltop value
END_LEVEL_MONTHS = 3      # end-of-data rule: last 3 months within 10% of the top
SEASONAL_CORR = 0.85      # an item is seasonal if its ups and downs repeat every 12 months
SEASONAL_AMPLITUDE = 0.25 # ... and the yearly swing is at least 25% of its average level


def all_months():
    """List of 'YYYY-MM' strings for the whole study window (264 months)."""
    return [str(p) for p in pd.period_range(config.START_MONTH, config.END_MONTH, freq="M")]


def month_index(month):
    """'YYYY-MM' -> position in the study window (2004-01 -> 0)."""
    return all_months().index(month)


def load_series(path=None):
    """Return {slug: np.array of 264 monthly values} from data/processed/series.csv."""
    path = path or os.path.join(config.PROCESSED_DIR, "series.csv")
    df = pd.read_csv(path)
    out = {}
    for slug, g in df.groupby("slug"):
        out[slug] = g.sort_values("month")["value"].to_numpy(dtype=float)
    return out


def smooth_centered(x):
    """3-month centred moving average (uses the month after: hindsight, labels only)."""
    return pd.Series(x).rolling(3, center=True, min_periods=1).mean().to_numpy()


def smooth_trailing(x):
    """3-month trailing moving average (past months only: safe for features)."""
    return pd.Series(x).rolling(3, min_periods=1).mean().to_numpy()


def smooth_yearly(x):
    """Centred 2x12-month moving average: removes the yearly up-and-down of seasonal items."""
    s = pd.Series(x).rolling(12, center=True, min_periods=6).mean()
    return s.rolling(2, center=True, min_periods=1).mean().to_numpy()


def seasonal_strength(x):
    """(correlation, amplitude) of the part of the curve left after removing the yearly average.
    correlation: how strongly each month repeats the same month one year earlier.
    amplitude:   size of that yearly swing relative to the item's average level."""
    x = np.asarray(x, dtype=float)
    resid = x - smooth_yearly(x)
    a, b = resid[12:], resid[:-12]
    corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
    amp = float(np.std(resid) / max(np.mean(x), 1.0))
    return corr, amp


def is_seasonal(x):
    corr, amp = seasonal_strength(x)
    return corr >= SEASONAL_CORR and amp >= SEASONAL_AMPLITUDE


def label_curve(x):
    """The curve the labelling rules are applied to: the 3-month average, or the
    yearly average for seasonal items (the guide: label the trend under the bumps)."""
    return smooth_yearly(x) if is_seasonal(x) else smooth_centered(x)


def dormant_line(s):
    lo, hi = float(np.min(s)), float(np.max(s))
    return lo + DORMANT_FRACTION * (hi - lo)


def find_hilltops(s, require_after=True):
    """Indices of hilltops in smoothed series s, following the labelling guide.

    A hilltop is a point that is
      1. above the dormant line,
      2. the highest point within PEAK_WINDOW months on either side
         (the first month of a flat top counts),
      3. at least PEAK_RISE_RATIO x the lowest point in the PEAK_LOOKBACK months before it.
    A hilltop in the final months only counts if the line has levelled off
    (end-of-data rule), otherwise the series is still Rising.
    """
    n = len(s)
    line = dormant_line(s)
    tops = []
    for i in range(1, n):
        if s[i] <= line:
            continue
        lo_w, hi_w = max(0, i - PEAK_WINDOW), min(n, i + PEAK_WINDOW + 1)
        window = s[lo_w:hi_w]
        if s[i] < window.max():
            continue
        if np.any(s[lo_w:i] == s[i]):        # not the first month of a flat top
            continue
        before = s[max(0, i - PEAK_LOOKBACK):i]
        if s[i] < PEAK_RISE_RATIO * max(before.min(), 1.0):
            continue
        if require_after and i > n - 1 - END_LEVEL_MONTHS:
            # end of data: only a peak if the last months stayed within 10% of it
            tail = s[n - END_LEVEL_MONTHS:]
            if not np.all(tail >= PEAK_BAND * s[i]) or i == n - 1:
                continue
        tops.append(i)
    return tops


def runs(mask):
    """Start/end index pairs (inclusive) of consecutive True values."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out
