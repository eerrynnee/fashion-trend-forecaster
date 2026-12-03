# Labelling Guide (v1.2)

How we assign a lifecycle stage to every month of every item. The rules below are applied by code in `src/autolabel.py`, which produces `data/labels/labels.csv` for all 15 jeans styles. We also apply them by hand to the 5 overlap styles (skinny, mom, bootcut, wide leg and low rise jeans), separately, to check that the written rules are clear enough for people to agree with each other and with the code (`src/agreement.py`).

Version history: v1 first draft · v1.1 dormant line and 18-month peak window, after testing on ballet flats · v1.2 seasonal items labelled on the yearly average; short non-peak bumps stay Dormant · v1.3 scope narrowed to 15 jeans styles; new worked example.

## What we label

- **Unit:** one style (e.g. `ripped_jeans`), every month from `2004-01` to `2025-12`, which is 264 months.
- **Format:** segments, not single months. One row = one stretch of months that share the same stage.
- **Look at:** the **dark line** on `results/figures/series_<slug>.png`: the 3-month moving average, or for **seasonal items** the 12-month (yearly) average. An item is seasonal when its ups and downs repeat every year (correlation with the same month a year earlier ≥ 0.85) and the yearly swing is at least 25% of its average level. The chart title says "(seasonal)" for these.
- **Hindsight is allowed.** You may look at the whole curve, including what happens after a month, when deciding its label. (The classifier will NOT get hindsight; that is the point.)

## The four stages

| Stage | Plain meaning | How to recognise it on the dark line |
|---|---|---|
| **Dormant** | Nobody much is searching for it | Below the item's **dormant line** for **6+ months**. Dormant line = lowest + 25% × (highest − lowest) of the dark line, e.g. lowest 8, highest 96 → 8 + 22 = **30**. Wiggles under the line stay Dormant. |
| **Rising** | Interest is building | The line climbs, more or less steadily, from a low point toward a peak. Small dips are fine if the overall direction is up. |
| **Peak** | At or near the top | The months where the line stays within **10%** of the hilltop value (top = 50 → everything ≥ 45). Usually 2-7 months; a long flat top (plateau) is all Peak. |
| **Declining** | Interest is fading | The line falls from a peak toward a low point. Ends when it becomes Dormant or starts a new Rising. |

**What counts as a peak (a "hilltop")?** A high point of the dark line that:

1. is **above the dormant line**, **and**
2. is the highest point within **18 months** on either side, **and**
3. is at least **1.5 times** the lowest point in the 2 years before it.

Bumps that fail any rule are not peaks: they stay inside whatever stage surrounds them (usually Dormant or Rising).

**End of the data:** if the line has levelled off within 10% of its top for the last 3+ months of 2025, label those months Peak and write `end of data` in notes.

**Revival** is not a label. A revival is simply Dormant → Rising → Peak happening again after an earlier peak. The rule engine detects it later.

## Step-by-step, for one item

1. **Open** `results/figures/series_<slug>.png`.
2. **Find the hilltops.** Mark every point that passes the two peak rules above. Most items have 1-3.
3. **Find the Dormant stretches.** Work out the dormant line (dashed line on the chart), then mark every stretch of 6+ months that stays under it.
4. **Draw the Peak segments.** For each hilltop, find the hilltop value, take 90% of it, and mark the months where the line stays at or above that level.
5. **Fill in between:**
   - Dormant (or the start) → Peak = **Rising**
   - Peak → Dormant (or the next Rising) = **Declining**
   - After a Declining, if the line turns up again before it ever gets low enough for Dormant, start a new **Rising** at the lowest point.
6. **Read the months.** Each vertical gridline is January of that year. Estimate the month between gridlines; being off by 1-2 months is acceptable. For exact boundaries, check the numbers in `data/processed/series.csv`.
7. **Write the rows** into your CSV (format below).
8. **Check:** the first row starts `2004-01`, the last row ends `2025-12`, and each row starts the month after the previous row ends. No gaps, no overlaps.

## Special cases

| Situation | What to do |
|---|---|
| **Same bump every year** (for example, a winter-only item) | That is seasonality, not a peak. The dark line on seasonal items' charts is already the yearly average: label that line. A single year's bump is never its own Peak. |
| **Short bump between two Dormant stretches** that fails the peak rules | Stays Dormant (if under 12 months long). |
| **Still climbing at the end** (2025) | Label it Rising up to `2025-12`. |
| **Still falling at the end** | Label it Declining up to `2025-12`. |
| **Always high and flat** (e.g. `jeans`) | If it never drops more than ~30% from its top, the whole high stretch is Peak. Note `always-on` in the notes column. |
| **Starts at zero** (word didn't exist yet, e.g. `barbiecore`) | Dormant until it first climbs. |
| **One single spike, nothing else** | Dormant → short Rising → Peak → Declining → Dormant. Note `one-off spike`. |
| **You honestly can't decide** | Pick the stage the curve is heading into, and write why in `notes`. |

## File format

One file per labeller for the overlap set (`data/labels/overlap_ericka.csv`, `data/labels/overlap_jomi.csv`), then one final file `data/labels/labels.csv`.

Worked example, `ripped_jeans` (lowest ≈ 5, highest ≈ 94, dormant line ≈ 27). It is not one of the 5 overlap styles, so it does not influence our hand labels:

```
slug,start,end,stage,notes
ripped_jeans,2004-01,2014-04,Dormant,
ripped_jeans,2014-05,2016-08,Rising,
ripped_jeans,2016-09,2018-01,Peak,
ripped_jeans,2018-02,2025-12,Declining,still falling at end of data
```

Why: the only hilltop is April 2017 (≈ 94), which passes all three peak rules. Peak months are those within 10% of it (≥ 84). Before the climb the curve stays under the dormant line for years, and after the peak it falls without ever going back under the line for 6+ months, so it stays Declining to the end.

Rules:

- `slug` exactly as in `src/config.py`
- `start`, `end` as `YYYY-MM`; both months are included in the segment
- `stage` exactly one of `Rising`, `Peak`, `Declining`, `Dormant` (capital first letter)
- `notes` optional; leave empty if nothing to say (keep the trailing comma)
- Rows sorted by slug, then start month

## Agreement

For the 5 overlap styles, each of us labels separately and does not look at the other's file. `src/agreement.py` then compares them month by month and reports Cohen's kappa. Target: **kappa ≥ 0.6**. If lower, we look at where we disagreed, fix the unclear rule in this guide (→ v2), and relabel the overlap items.
