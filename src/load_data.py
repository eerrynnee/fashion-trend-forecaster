"""Read the raw Google Trends CSVs and combine them into one long table.

Input : data/raw/<slug>.csv  (one file per item, downloaded by hand)
Output: data/processed/series.csv  with columns: slug, month, value

Run from the repo root:
    python -m src.load_data
"""
import os

import pandas as pd

from src import config

DATE_HEADERS = ("month", "week", "day", "time")
EXPECTED_MONTHS = len(pd.period_range(config.START_MONTH, config.END_MONTH, freq="M"))  # 264


def find_header_row(path):
    """Google Trends puts a few text lines (e.g. 'Category: All categories')
    above the real header. Return the index of the header line."""
    with open(path, encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            first_cell = line.split(",")[0].strip().strip('"').lower()
            if first_cell in DATE_HEADERS:
                return i
    raise ValueError(f"{path}: no header row starting with Month/Week/Day/Time found")


def read_trends_csv(path):
    """Return a DataFrame with columns: month (YYYY-MM text), value (float)."""
    df = pd.read_csv(path, skiprows=find_header_row(path), encoding="utf-8-sig")

    if df.shape[1] != 2:
        raise ValueError(f"{path}: expected 2 columns (date, value), found {df.shape[1]}. "
                         "Was more than one search term compared in this download?")
    df.columns = ["date", "value"]

    # '<1' means 'less than 1' -> use 0.5
    df["value"] = df["value"].astype(str).str.strip().replace("<1", "0.5")
    df["value"] = pd.to_numeric(df["value"], errors="raise")

    df["month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")

    # Monthly data has one row per month already; if a file came out weekly,
    # this averages the weeks into months so every item has the same shape.
    df = df.groupby("month", as_index=False)["value"].mean()

    # Keep only the study window (2004-01 to 2025-12)
    df = df[(df["month"] >= config.START_MONTH) & (df["month"] <= config.END_MONTH)]
    return df


def main():
    frames = []
    problems = []

    print(f"{'slug':<20}{'months':>7}{'mean':>8}{'zeros':>7}")
    for slug in config.ITEMS:
        path = os.path.join(config.RAW_DIR, f"{slug}.csv")
        if not os.path.exists(path):
            problems.append(f"missing file: {path}")
            continue

        df = read_trends_csv(path)
        df.insert(0, "slug", slug)
        frames.append(df)

        n_zero = int((df["value"] == 0).sum())
        print(f"{slug:<20}{len(df):>7}{df['value'].mean():>8.1f}{n_zero:>7}")

        if len(df) != EXPECTED_MONTHS:
            problems.append(f"{slug}: {len(df)} months, expected {EXPECTED_MONTHS}")
        if n_zero > EXPECTED_MONTHS / 2:
            problems.append(f"{slug}: {n_zero} zero months -- probably too quiet, consider swapping")

    if not frames:
        raise SystemExit("No CSVs loaded. Are the files in data/raw/ and named <slug>.csv?")

    series = pd.concat(frames, ignore_index=True)
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(config.PROCESSED_DIR, "series.csv")
    series.to_csv(out_path, index=False)

    print(f"\nSaved {len(series)} rows for {series['slug'].nunique()} items to {out_path}")
    if problems:
        print("\nCHECK THESE:")
        for p in problems:
            print("  -", p)
    else:
        print("All items OK.")


if __name__ == "__main__":
    main()
