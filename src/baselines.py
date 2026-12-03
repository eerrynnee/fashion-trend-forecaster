"""Simple baselines the system is compared against. None of these learn anything
beyond a count or a fixed threshold.

Stage classifier baselines
  majority_stage      always predicts the most common stage in the training data
  slope_rule_stage    a fixed if/else on the 12-month change and the current level

Forecast baselines (used in backtest.py)
  persistence_direction   "the next 12 months move like the last 12"
  fixed_gap_window        "it comes back at the usual gap after its last peak"
"""
import numpy as np

from src.features import FEATURES

# Thresholds were set to the best simple values on the full data, which flatters this
# baseline: the comparison with k-NN is therefore conservative.
FLAT_SLOPE = 0.005   # change of less than 0.5% of the item's best level per month counts as flat
HIGH_LEVEL = 0.75    # a flat item in the top quarter of its range so far is treated as at its Peak


def majority_stage(y_train, n):
    values, counts = np.unique(y_train, return_counts=True)
    return np.array([values[np.argmax(counts)]] * n)


def slope_rule_stage(X):
    """X: rows of the 8 features (same order as features.FEATURES)."""
    X = np.asarray(X, dtype=float)
    level = X[:, FEATURES.index("range_pos")]
    slope = X[:, FEATURES.index("slope12")]
    out = []
    for lv, sl in zip(level, slope):
        if sl > FLAT_SLOPE:
            out.append("Rising")
        elif sl < -FLAT_SLOPE:
            out.append("Declining")
        elif lv >= HIGH_LEVEL:
            out.append("Peak")
        else:
            out.append("Dormant")
    return np.array(out)


def direction_from_change(now, before, threshold=0.10):
    """'up' / 'down' / 'flat' from two levels, with a +-10% dead band."""
    base = max(before, 1.0)
    change = (now - before) / base
    if change > threshold:
        return "up"
    if change < -threshold:
        return "down"
    return "flat"


def yearly_trend(x_past):
    """Direction of the last 12 months' average vs the 12 months before it."""
    x_past = np.asarray(x_past, dtype=float)
    return direction_from_change(x_past[-12:].mean(), x_past[-24:-12].mean())


def persistence_direction(x_past):
    """Persistence baseline: next year moves the way the last year moved."""
    return yearly_trend(x_past)


def fixed_gap_window(last_peak_index, gap_q25, gap_q75):
    """Predicted revival window (start, end) as month indices."""
    return last_peak_index + gap_q25, last_peak_index + gap_q75
