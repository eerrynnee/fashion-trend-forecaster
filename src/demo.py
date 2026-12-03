"""Live demo: one item in, forecast + explanation out.

Examples (from the repo root):
    python -m src.demo flare_jeans                      forecast from the latest data (Dec 2025)
    python -m src.demo flare_jeans --cutoff 2020-12     pretend it is Dec 2020, then show what really happened
    python -m src.demo --csv path/to/new_item.csv       any new Google Trends CSV (e.g. a term from the audience)

The classifier is trained only on data up to the cutoff. When the item is one of
one of our items, its own months are left out of training, so its answer is derived, not
looked up.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.backtest import actual_direction, actual_revival
from src.cycles import pooled_gap_stats
from src.forecast import forecast_item, train_classifier
from src.load_data import read_trends_csv
from src.rules import explain
from src.timeseries import all_months, label_curve, load_series


def load_new_csv(path):
    df = read_trends_csv(path)
    months = all_months()
    s = df.set_index("month")["value"].reindex(months)
    if s.isna().any():
        missing = int(s.isna().sum())
        print(f"(note: {missing} months missing in the CSV were filled with the nearest value)")
        s = s.ffill().bfill()
    return s.to_numpy(dtype=float)


def plot_forecast(x, c, facts, name, months, path):
    dates = pd.to_datetime(months)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(dates[: c + 1], x[: c + 1], color="#1f77b4", linewidth=1.4, label="known at cutoff")
    if c + 1 < len(x):
        ax.plot(dates[c:], x[c:], color="lightgray", linewidth=1.2, label="what happened next")
    ax.axvline(dates[c], color="black", linestyle=":", linewidth=1)
    win = facts.get("revival_window")
    if win:
        a = dates[min(win[0], len(dates) - 1)]
        b = dates[min(win[1], len(dates) - 1)]
        ax.axvspan(a, b, color="orange", alpha=0.2, label="expected revival window")
    ax.set_title(f"{name}: {facts['stage']} ({facts['stage_confidence']:.0%}) -> "
                 f"{facts['direction']} | {facts['conclusion']}", fontsize=10)
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug", nargs="?", help="one of our items, e.g. flare_jeans")
    ap.add_argument("--csv", help="path to a new Google Trends CSV instead of a slug")
    ap.add_argument("--cutoff", default=config.END_MONTH, help="YYYY-MM, default 2025-12")
    args = ap.parse_args()
    if not args.slug and not args.csv:
        ap.error("give an item slug or --csv")

    months = all_months()
    c = months.index(args.cutoff)
    series = load_series()

    if args.csv:
        name = os.path.splitext(os.path.basename(args.csv))[0]
        x = load_new_csv(args.csv)
        train_items = config.ITEMS
    else:
        name = args.slug
        if name not in series:
            raise SystemExit(f"unknown item '{name}'. Choose from: {', '.join(config.ITEMS)}")
        x = series[name]
        train_items = [s for s in config.ITEMS if s != name]     # leave the item itself out

    past = {s: series[s][: c + 1] for s in train_items}
    print(f"Training k-NN on {len(train_items)} items, data up to {args.cutoff} ...")
    model, k = train_classifier(past)
    pooled = pooled_gap_stats(past)
    facts, trace, (idx, dist) = forecast_item(x[: c + 1], model, pooled)

    print(f"\n=== {name} as of {args.cutoff} ===")
    print(f"Stage: {facts['stage']}  (confidence {facts['stage_confidence']:.0%}, k = {k})")
    print("Nearest neighbours (other items' months that looked most similar):")
    for i, d in list(zip(idx, dist))[:5]:
        r = model.rows_.iloc[i]
        print(f"   {r['slug']:<18} {r['month']}  {r['stage']:<9}  distance {d:.2f}")
    print(f"\nCycle facts: {facts['n_peaks']} confirmed peak(s)"
          + (f", last in {months[facts['last_peak']]} ({facts['months_since_peak']} months ago)"
             if facts["last_peak"] is not None else "")
          + f"; seasonal: {facts['seasonal']}; last 12 months' trend: {facts['trend_direction']}")
    print("\nRules fired:")
    print(explain(facts, trace, months))
    print(f"\nFORECAST  direction next 12 months: {facts['direction'].upper()}"
          f"  |  {facts['conclusion']}  |  action: {facts.get('action')}")

    if c + 12 < len(months):
        print(f"\nWHAT REALLY HAPPENED  direction: {actual_direction(x, c).upper()}", end="")
        if facts["last_peak"] is not None:
            rev = actual_revival(x, facts["last_peak"], c)
            print(f"  |  next revival peak: {months[rev] if rev is not None else 'none by 2025-12'}", end="")
        print()

    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out = os.path.join(config.FIGURES_DIR, f"demo_{name}_{args.cutoff}.png")
    plot_forecast(x, c, facts, name, months, out)
    print(f"\nChart saved to {out}")


if __name__ == "__main__":
    main()
