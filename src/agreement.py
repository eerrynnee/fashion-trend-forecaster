"""Compare stage labels month by month and report Cohen's kappa.

Compares, for the overlap items:
  - each hand-labelled file in data/labels/ (overlap_ericka.csv, overlap_jomi.csv)
    against the rule-based labels in data/labels/labels.csv
  - the two hand-labelled files against each other, if both exist

Kappa measures agreement beyond chance: 1 = perfect, 0 = no better than chance.
Above 0.6 is usually read as substantial agreement.

Output: results/tables/label_agreement.csv  (one row per comparison)
        results/tables/label_disagreements.csv  (every month where two labellers differ)

Run from the repo root:
    python -m src.agreement
"""
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import config
from src.autolabel import segments_to_months

HAND_FILES = {"ericka": "overlap_ericka.csv", "jomi": "overlap_jomi.csv"}


def load_months(path):
    seg = pd.read_csv(path, dtype=str).fillna("")
    seg["stage"] = seg["stage"].str.strip()
    bad = set(seg["stage"]) - set(config.STAGES)
    if bad:
        raise ValueError(f"{path}: unknown stage name(s) {bad}. Use exactly {config.STAGES}")
    return segments_to_months(seg)


def compare(a, b, name_a, name_b):
    merged = a.merge(b, on=["slug", "month"], suffixes=(f"_{name_a}", f"_{name_b}"))
    if merged.empty:
        return None, None
    ya, yb = merged[f"stage_{name_a}"], merged[f"stage_{name_b}"]
    row = {"comparison": f"{name_a} vs {name_b}", "items": merged["slug"].nunique(),
           "months": len(merged), "agreement": round((ya == yb).mean(), 3),
           "kappa": round(cohen_kappa_score(ya, yb, labels=config.STAGES), 3)}
    diffs = merged[ya != yb].assign(comparison=row["comparison"])
    return row, diffs


def main():
    rules = segments_to_months(pd.read_csv(os.path.join(config.LABELS_DIR, "labels.csv")))
    hand = {}
    for who, fname in HAND_FILES.items():
        path = os.path.join(config.LABELS_DIR, fname)
        if os.path.exists(path):
            hand[who] = load_months(path)
            print(f"Loaded {fname}: {hand[who]['slug'].nunique()} items")
    if not hand:
        print("No hand-labelled files found in data/labels/ (overlap_ericka.csv, overlap_jomi.csv).")
        return

    rows, diffs = [], []
    for who, df in hand.items():
        r, d = compare(df, rules, who, "rules")
        if r:
            rows.append(r)
            diffs.append(d)
    if len(hand) == 2:
        r, d = compare(hand["ericka"], hand["jomi"], "ericka", "jomi")
        if r:
            rows.append(r)
            diffs.append(d)

    out = pd.DataFrame(rows)
    os.makedirs(config.TABLES_DIR, exist_ok=True)
    out.to_csv(os.path.join(config.TABLES_DIR, "label_agreement.csv"), index=False)
    pd.concat(diffs).to_csv(os.path.join(config.TABLES_DIR, "label_disagreements.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
