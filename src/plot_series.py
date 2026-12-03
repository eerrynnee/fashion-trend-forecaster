"""Plot every item's Google Trends curve.

Input : data/processed/series.csv  (made by load_data)
        data/labels/labels.csv     (optional; made by autolabel) -> stages shaded in colour
Output: results/figures/all_items_grid.png       one small chart per item
        results/figures/series_<slug>.png         one large chart per item

Each large chart shows the raw monthly values (gray), the curve the labelling rules
read (dark line: 3-month average, or the yearly average for seasonal items), the
dormant line (dashed) and, once labels exist, the stage of every month as a coloured band.

Run from the repo root:
    python -m src.plot_series
"""
import os

import matplotlib

matplotlib.use("Agg")  # save files only, no pop-up windows
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.timeseries import dormant_line, is_seasonal, label_curve

STAGE_COLOURS = {"Rising": "#9be29b", "Peak": "#f4a261", "Declining": "#f7c6c6", "Dormant": "#e6e6e6"}


def load_series():
    path = os.path.join(config.PROCESSED_DIR, "series.csv")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["month"])
    return df


def load_label_months():
    path = os.path.join(config.LABELS_DIR, "labels.csv")
    if not os.path.exists(path):
        return None
    from src.autolabel import segments_to_months
    return segments_to_months(pd.read_csv(path))


def plot_grid(df):
    cols = 6
    rows = -(-len(config.ITEMS) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.2), sharex=True, sharey=True)
    for ax, slug in zip(axes.flat, config.ITEMS):
        item = df[df["slug"] == slug]
        ax.plot(item["date"], item["value"], linewidth=0.9)
        ax.set_title(slug, fontsize=9)
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(config.ITEMS):]:
        ax.axis("off")
    fig.suptitle("Google Trends interest, 2004-01 to 2025-12 (each item scaled to its own max = 100)")
    fig.tight_layout()
    out = os.path.join(config.FIGURES_DIR, "all_items_grid.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


def plot_each(df, labels):
    for slug in config.ITEMS:
        item = df[df["slug"] == slug].reset_index(drop=True)
        x = item["value"].to_numpy()
        curve = label_curve(x)
        seasonal = is_seasonal(x)
        line = dormant_line(curve)

        fig, ax = plt.subplots(figsize=(12, 4))
        if labels is not None:
            lab = labels[labels["slug"] == slug].set_index("month")["stage"]
            for i, row in item.iterrows():
                stage = lab.get(row["month"])
                if stage:
                    ax.axvspan(row["date"], row["date"] + pd.DateOffset(months=1),
                               color=STAGE_COLOURS[stage], linewidth=0)
        ax.plot(item["date"], x, color="gray", linewidth=0.8, alpha=0.7, label="monthly")
        ax.plot(item["date"], curve, color="#1f4e79", linewidth=1.8,
                label="yearly average (seasonal item)" if seasonal else "3-month average")
        ax.axhline(line, linestyle="--", color="black", linewidth=0.8, label=f"dormant line ({line:.0f})")
        if labels is not None:
            for stage, colour in STAGE_COLOURS.items():
                ax.fill_between([], [], color=colour, label=stage)
        ax.set_title(slug + ("  (seasonal)" if seasonal else ""))
        ax.set_ylim(0, 105)
        ax.set_ylabel("interest (0-100)")
        ax.set_xticks(pd.date_range("2004-01-01", "2026-01-01", freq="YS"))
        ax.set_xticklabels([str(y) for y in range(2004, 2027)], rotation=90, fontsize=8)
        ax.set_xlim(item["date"].iloc[0] - pd.Timedelta(days=20), item["date"].iloc[-1] + pd.Timedelta(days=20))
        ax.legend(loc="upper left", fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(config.FIGURES_DIR, f"series_{slug}.png"), dpi=120)
        plt.close(fig)
    print(f"Saved {len(config.ITEMS)} single-item charts to {config.FIGURES_DIR}")


def main():
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    df = load_series()
    plot_grid(df)
    plot_each(df, load_label_months())


if __name__ == "__main__":
    main()
