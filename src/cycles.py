"""Cycle analysis: find each item's peaks and measure the gaps between them.

Two uses:
  1. Research question (objective 4): over the full 2004-2025 data, how many
     months pass between one peak of an item and the next?  -> revival_gaps.csv
  2. Facts for the rule engine at a given month: what has happened to the item
     SO FAR (past data only): its confirmed peaks, how long since the last one,
     whether it went dormant after it, and the usual gap length.

Run from the repo root (after autolabel):
    python -m src.cycles
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.timeseries import (DORMANT_MIN_MONTHS, all_months, dormant_line, find_hilltops,
                            is_seasonal, label_curve, load_series, runs)

CONFIRM_MONTHS = 6      # a peak is confirmed once 6+ months have passed ...
CONFIRM_DROP = 0.80     # ... and the curve has fallen to 80% of the peak or lower
MIN_POOLED_GAPS = 3     # need at least this many gaps across items to use their median


def hindsight_peaks(x):
    """Peaks over the full series (same rule as the labels)."""
    return find_hilltops(label_curve(x))


def confirmed_peaks(x_past):
    """Peaks that can be known at the last month of x_past (past data only)."""
    s = label_curve(x_past)
    t = len(s) - 1
    out = []
    for i in find_hilltops(s, require_after=False):
        if t - i >= CONFIRM_MONTHS and s[i:].min() <= CONFIRM_DROP * s[i]:
            out.append(i)
    return out


def gaps_from_peaks(peaks):
    return [b - a for a, b in zip(peaks, peaks[1:])]


def pooled_gap_stats(series_past):
    """Median and quartiles of all peak-to-peak gaps across items (past data only)."""
    gaps = []
    for x in series_past.values():
        gaps += gaps_from_peaks(confirmed_peaks(x))
    if len(gaps) < MIN_POOLED_GAPS:
        return None
    q25, med, q75 = np.percentile(gaps, [25, 50, 75])
    return {"gap_q25": float(q25), "gap_median": float(med), "gap_q75": float(q75), "n_gaps": len(gaps)}


def cycle_facts(x_past, pooled=None):
    """Facts about one item, known at the last month of x_past."""
    x_past = np.asarray(x_past, dtype=float)
    t = len(x_past) - 1
    s = label_curve(x_past)
    peaks = confirmed_peaks(x_past)
    facts = {
        "now": t,
        "n_peaks": len(peaks),
        "seasonal": bool(is_seasonal(x_past)) if len(x_past) >= 36 else False,
        "pooled_gap_q25": pooled["gap_q25"] if pooled else None,
        "pooled_gap_median": pooled["gap_median"] if pooled else None,
        "pooled_gap_q75": pooled["gap_q75"] if pooled else None,
    }
    if peaks:
        lp = peaks[-1]
        after = s[lp:]
        line = dormant_line(s)
        dormant_runs = [r for r in runs(after < line) if r[1] - r[0] + 1 >= DORMANT_MIN_MONTHS]
        facts.update({
            "last_peak": lp,
            "months_since_peak": t - lp,
            "trough_ratio": float(after.min() / max(s[lp], 1e-9)),   # how deep it fell after the peak
            "dormant_since_peak": bool(dormant_runs),
            "own_gap": float(np.mean(gaps_from_peaks(peaks))) if len(peaks) >= 2 else None,
        })
    else:
        facts.update({"last_peak": None, "months_since_peak": None, "trough_ratio": None,
                      "dormant_since_peak": False, "own_gap": None})
    return facts


def main():
    series = load_series()
    months = all_months()
    peak_rows, gap_rows = [], []
    for slug in config.ITEMS:
        s = label_curve(series[slug])
        peaks = hindsight_peaks(series[slug])
        for p in peaks:
            peak_rows.append({"slug": slug, "peak_month": months[p], "peak_value": round(float(s[p]), 1)})
        for a, b in zip(peaks, peaks[1:]):
            gap_rows.append({"slug": slug, "from_peak": months[a], "to_peak": months[b],
                             "gap_months": b - a, "gap_years": round((b - a) / 12, 1)})

    peaks_df, gaps_df = pd.DataFrame(peak_rows), pd.DataFrame(gap_rows)
    os.makedirs(config.TABLES_DIR, exist_ok=True)
    peaks_df.to_csv(os.path.join(config.TABLES_DIR, "peaks.csv"), index=False)
    gaps_df.to_csv(os.path.join(config.TABLES_DIR, "revival_gaps.csv"), index=False)

    n_items_with_return = gaps_df["slug"].nunique()
    g = gaps_df["gap_months"]
    print(f"{len(peaks_df)} peaks in {peaks_df['slug'].nunique()} items; "
          f"{len(gaps_df)} peak-to-peak gaps in {n_items_with_return} items")
    print(f"Gap (months): median {g.median():.0f}, quartiles {g.quantile(.25):.0f}-{g.quantile(.75):.0f}, "
          f"range {g.min()}-{g.max()}  (= median {g.median() / 12:.1f} years)")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(g / 12, bins=np.arange(0, 22, 1), edgecolor="white")
    ax.axvline(g.median() / 12, color="black", linestyle="--", linewidth=1,
               label=f"median {g.median() / 12:.1f} years")
    ax.set_xlabel("years from one peak to the next (same item)")
    ax.set_ylabel("number of gaps")
    ax.set_title("How long until a fashion item peaks again? (Google Trends 2004-2025)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "gap_distribution.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
