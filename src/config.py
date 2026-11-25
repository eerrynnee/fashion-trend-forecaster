# Shared settings: every script imports from here.

ITEMS = [
    # Ericka (1-17)
    "mini_skirt", "ballet_flats", "bootcut_jeans", "flare_jeans", "low_rise_jeans",
    "cargo_pants", "bucket_hat", "skinny_jeans", "mom_jeans", "jeggings",
    "harem_pants", "peplum_top", "ugg_boots", "puffer_jacket", "knee_high_boots",
    "jeans", "y2k",
    # Jomi (18-33)
    "fanny_pack", "scrunchie", "platform_shoes", "slip_dress", "corset_top",
    "trucker_hat", "bodycon_dress", "choker_necklace", "gladiator_sandals",
    "capri_pants", "boyfriend_jeans", "maxi_dress", "leg_warmers", "leggings",
    "barbiecore", "tie_dye",
]

OVERLAP_ITEMS = ["ballet_flats", "skinny_jeans", "ugg_boots", "y2k",
                 "scrunchie", "capri_pants", "barbiecore"]

STAGES = ["Rising", "Peak", "Declining", "Dormant"]

START_MONTH = "2004-01"
END_MONTH = "2025-12"
CUTOFFS = ["2012-12", "2015-12", "2018-12"]

SEED = 170

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
LABELS_DIR = "data/labels"
FIGURES_DIR = "results/figures"
TABLES_DIR = "results/tables"