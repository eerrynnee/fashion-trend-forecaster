# Shared settings: every script imports from here.

# Jeans styles studied (one Google Trends search term each, saved as data/raw/<slug>.csv).
# Chosen with the keyword selector rules in docs/keyword_selection.md.
ITEMS = [
    # downloaded first
    "bootcut_jeans", "flare_jeans", "low_rise_jeans", "skinny_jeans",
    "mom_jeans", "jeggings", "boyfriend_jeans",
    # added when the scope was narrowed to jeans
    "wide_leg_jeans", "straight_leg_jeans", "baggy_jeans", "high_waisted_jeans",
    "barrel_jeans", "cargo_jeans", "ripped_jeans",
    # control: always popular, no cycle expected
    "jeans",
]

# Hand-labelled by both of us, separately, to check the labelling rules (src/agreement.py)
OVERLAP_ITEMS = ["skinny_jeans", "mom_jeans", "bootcut_jeans", "wide_leg_jeans", "low_rise_jeans"]

STAGES = ["Rising", "Peak", "Declining", "Dormant"]

START_MONTH = "2004-01"
END_MONTH = "2025-12"

# Backtest cutoffs: the system sees only data up to the cutoff and forecasts what comes after.
# 2020-12 is the main split (train 2004-2020, check against 2021-2025).
MAIN_CUTOFF = "2020-12"
CUTOFFS = ["2015-12", "2018-12", "2020-12"]

SEED = 170

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
LABELS_DIR = "data/labels"
FIGURES_DIR = "results/figures"
TABLES_DIR = "results/tables"

# Extra cutoffs (every December) used only to check the 12-month direction forecast
DIRECTION_CUTOFFS = [f"{y}-12" for y in range(2008, 2025)]

# Named test cases: (slug, cutoff, category, what it tests). Fixed before running the backtest.
TEST_CASES = [
    ("low_rise_jeans",     "2020-12", "normal",  "early-2000s style, long dormant, expected to return"),
    ("flare_jeans",        "2020-12", "normal",  "early-2000s style, expected to return"),
    ("bootcut_jeans",      "2020-12", "normal",  "mid-2000s style, expected to return"),
    ("skinny_jeans",       "2020-12", "normal",  "dominant 2010s style, expected to fade"),
    ("straight_leg_jeans", "2020-12", "normal",  "rising style (best-selling fit in 2021)"),
    ("wide_leg_jeans",     "2018-12", "normal",  "rising style after skinny jeans"),
    ("mom_jeans",          "2018-12", "normal",  "steady multi-year climb"),
    ("baggy_jeans",        "2020-12", "normal",  "rising style"),
    ("jeggings",           "2015-12", "normal",  "faded after an early-2010s peak"),
    ("boyfriend_jeans",    "2018-12", "edge",    "one long peak, then a fade"),
    ("barrel_jeans",       "2020-12", "edge",    "very new style: almost no history at the cutoff"),
    ("cargo_jeans",        "2018-12", "edge",    "little history before its 2022 trend"),
    ("high_waisted_jeans", "2015-12", "edge",    "general cut that overlaps other styles"),
    ("jeans",              "2015-12", "failure", "always-popular generic term, no cycle"),
    ("ripped_jeans",       "2020-12", "failure", "a finish, not a cut: may follow other styles"),
]
