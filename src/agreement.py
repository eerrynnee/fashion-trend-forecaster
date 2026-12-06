"""Compare hand labels with the rule labels (and with each other) month by month: agreement and Cohen's kappa.

Run: python -m src.agreement
"""
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import config
from src.autolabel import segments_to_months

HAND_FILES = {"ericka": "overlap_ericka.csv", "jomi": "overlap_jomi.csv"}
# manually labelled files are taken here
# can also work if only one file is available


def load_months(path):
    """reads one hand-label file and expand it to one row per style and month."""

    seg = pd.read_csv(path, dtype=str).fillna("")
    seg["stage"] = seg["stage"].str.strip()
    bad = set(seg["stage"]) - set(config.STAGES)
    if bad: # this stops it early and counts typos as disagreements
        raise ValueError(f"{path}: unknown stage name(s) {bad}. Use exactly {config.STAGES}")
    return segments_to_months(seg)


def compare(a, b, name_a, name_b):
    """compare two month-by-month labellings of the same styles.
    returns a summary row (months compared, share agreeing, Cohen's kappa) and the table
    of months where the two disagree. Returns (None, None) if they share no months."""

    # only (style, month) pairs labelled by both sides are compared
    merged = a.merge(b, on=["slug", "month"], suffixes=(f"_{name_a}", f"_{name_b}"))
    # agreement = share of months with the same stage
    # most labels are dormant, so it is very likely both may agree on plenty of dormant months
    # kappa corrects, 1 is perfect and 0 is likely chance
    # labels=config.STAGES fixes the stage order, a stage one side never uses does not break the score
    if merged.empty:
        return None, None
    ya, yb = merged[f"stage_{name_a}"], merged[f"stage_{name_b}"]
    row = {"comparison": f"{name_a} vs {name_b}", "items": merged["slug"].nunique(),
           "months": len(merged), "agreement": round((ya == yb).mean(), 3),
           "kappa": round(cohen_kappa_score(ya, yb, labels=config.STAGES), 3)}
    # disagreement results
    diffs = merged[ya != yb].assign(comparison=row["comparison"])
    return row, diffs


def main():
    # follows autolabel.py rule labelling from the label guide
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
    if len(hand) == 2: # checks if both hand-labelled files exist 
        r, d = compare(hand["ericka"], hand["jomi"], "ericka", "jomi")
        if r:
            rows.append(r)
            diffs.append(d)
    # expected outputs:
    out = pd.DataFrame(rows)
    os.makedirs(config.TABLES_DIR, exist_ok=True)
    # creates or updates the agreements between both hand-labelling
    out.to_csv(os.path.join(config.TABLES_DIR, "label_agreement.csv"), index=False)
    # creates or updates the disagreements between both hand-labelling
    pd.concat(diffs).to_csv(os.path.join(config.TABLES_DIR, "label_disagreements.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
