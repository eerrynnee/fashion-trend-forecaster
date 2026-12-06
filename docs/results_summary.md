# Results Summary

All numbers come from `python -m src.run_all` (seed 170) on the 15 jeans styles and can be found in `results/tables/`.

## 1. The cycle in jeans is a swing between styles

**Peak years by style** (from `peaks.csv`; a style can peak more than once):

| Style | Peak(s) |
|---|---|
| boyfriend jeans | 2009, 2015 |
| skinny jeans | 2009, 2012 |
| jeggings | 2011, 2015, 2017 |
| high waisted jeans | 2014 |
| ripped jeans | 2017 |
| mom jeans | 2020 |
| straight leg jeans | 2021, 2025 |
| bootcut jeans | 2021 |
| cargo jeans | 2023 |
| wide leg, barrel, flare jeans | 2025 (still at the top in late 2025) |
| low rise, baggy, jeans | no peak found by the rules |

Slim and fitted styles (skinny, jeggings, high waisted, ripped) peaked between 2009 and 2017 and have been falling since. Looser and wider styles (straight, wide leg, baggy, barrel, cargo), plus the early-2000s cuts flare, bootcut and low rise, have been climbing since about 2020. This matches the industry view that denim shifts between slim and wide every ten to fifteen years (Marianne McDonald, Citizens of Humanity, in Fast Company, 2024; see `docs/keyword_selection.md`).

**Within a single style, repeat peaks are rare.** 17 peaks were found in 12 of the 15 styles, but only 4 styles peaked twice or more, giving 5 peak-to-peak gaps: median **48 months (4 years)**, range 34–66 months. That is too few gaps to call it a reliable cycle length.

Low rise, flare and bootcut jeans *are* coming back now, but their first peak was at or before January 2004, where Google Trends begins. The rules cannot see that first peak, so these comebacks are not counted as revivals.

## 2. Stage classifier (k-NN), leave-one-style-out

3,780 style-months, 15 folds, each style fully held out.

| Method | Accuracy | Macro-F1 | F1 Rising | F1 Peak | F1 Declining | F1 Dormant |
|---|---|---|---|---|---|---|
| **Our k-NN** | **0.559** | **0.395** | 0.418 | 0.023 | 0.473 | 0.665 |
| scikit-learn k-NN (check) | 0.558 | 0.392 | 0.408 | 0.024 | 0.472 | 0.664 |
| Slope rule (baseline) | 0.414 | 0.343 | 0.447 | 0.011 | 0.487 | 0.426 |
| Majority class (baseline) | 0.567 | 0.181 | 0 | 0 | 0 | 0.723 |

- **Our k-NN beats the slope rule** on accuracy (+14.5 points) and macro-F1 (+0.05).
- **The majority baseline** ("always Dormant") has slightly higher accuracy, because 58% of months are Dormant, but it never names any other stage (macro-F1 0.18). Macro-F1 weighs all four stages equally, so it is the fairer measure here.
- **Our k-NN matches scikit-learn's** on 98.9% of predictions, so the implementation is correct.
- **k chosen per fold:** 31 (6 folds), 3 (5), and 1, 5, 11, 21 (1 each).

Confusion matrix (rows = label, columns = prediction):

| | Rising | Peak | Declining | Dormant |
|---|---|---|---|---|
| Rising | **306** | 43 | 69 | 357 |
| Peak | 57 | **2** | 7 | 22 |
| Declining | 76 | 0 | **403** | 296 |
| Dormant | 251 | 38 | 451 | **1,402** |

**Where it fails.**

- **Peak is almost never found** (2 of 88 months). It is rare and only certain after the fall begins.
- **Dormant and Declining are often confused** (451 and 296 months), because both are low and flat-to-falling.
- **Many Rising months are called Dormant** (357). The labels judge "low" against the whole 22 years, so a style that later became huge counts as Dormant early on. The classifier, which only sees the past, cannot know that yet.

## 3. Forecasts, backtest

### 12-month direction

| Cutoffs | Our system | Persistence baseline |
|---|---|---|
| **Main split, Dec 2020** (learn 2004–2020, check 2021) | **0.667 (10 of 15)** | **0.800 (12 of 15)** |
| Dec 2015 / 2018 | 0.533 / 0.467 | 0.600 / 0.533 |
| All test cutoffs, Dec 2012–2024 (13 × 15) | 0.538 | 0.687 |
| Development cutoffs, Dec 2008–2011 | 0.433 | 0.450 |

**Persistence ("next year moves like last year") beats our rules.** From 2020 onwards most styles kept moving the way they had been moving: the wide styles kept rising and the slim styles kept fading. A steady momentum like that is exactly what persistence captures. Our rules add stage information, but when the classifier is wrong about the stage, it pulls the forecast away from the trend.

### Revival (styles that had a confirmed peak before the cutoff)

| Cutoffs 2015 + 2018 + 2020 | Our system | Fixed-gap baseline |
|---|---|---|
| Revival windows predicted | 8 | 13 |
| Hits (new peak inside the window ± 6 months) | 0 | 1 |
| Real revivals to find | 14 | 14 |

**Neither method predicts revivals in this data.** Few styles peaked twice (section 1), so gap estimates are poor, and the comebacks that did happen (low rise, flare, bootcut) have their first peak before 2004.

## 4. Named test cases (fixed before running)

| Style | Cutoff | Type | Stage (conf.) | Forecast | Actual | Correct |
|---|---|---|---|---|---|---|
| low_rise_jeans | 2020 | normal | Rising (100%) | up | up | yes |
| flare_jeans | 2020 | normal | Rising (100%) | up | up | yes |
| bootcut_jeans | 2020 | normal | Dormant (100%) | up | up | yes |
| skinny_jeans | 2020 | normal | Declining (100%) | flat | flat | yes |
| straight_leg_jeans | 2020 | normal | Rising (67%) | up | up | yes |
| wide_leg_jeans | 2018 | normal | Rising (82%) | up | up | yes |
| mom_jeans | 2018 | normal | Rising (45%) | up | up | yes |
| baggy_jeans | 2020 | normal | Rising (100%) | up | up | yes |
| jeggings | 2015 | normal | Rising (100%) | up | down | no |
| boyfriend_jeans | 2018 | edge | Rising (91%) | down | flat | no |
| barrel_jeans | 2020 | edge | Dormant (100%) | up | up | yes |
| cargo_jeans | 2018 | edge | Rising (91%) | up | up | yes |
| high_waisted_jeans | 2015 | edge | Rising (100%) | up | up | yes |
| jeans | 2015 | failure | Rising (100%) | up | flat | no |
| ripped_jeans | 2020 | failure | Declining (100%) | up | flat | no |

**Direction correct: 11 of 15.**

- **Bootcut 2020** is a good derived case: labelled Dormant, but the rules followed its upward trend and forecast "up", which happened.
- **Jeggings 2015:** called Rising just before its sharp fall.
- **Ripped 2020:** an expected-revival window (2021) pushed the forecast up while it kept fading.
- **Jeans, the control:** still searched at a steady level, so the "up" forecast was wrong.

## 5. 2026 forecast (from all data up to December 2025)

| Expected to rise ("stock up") | Expected to stay flat ("hold") |
|---|---|
| wide leg, straight leg, baggy, bootcut, low rise, flare, cargo, barrel | skinny, mom, jeggings, boyfriend, high waisted, ripped, jeans |

The forecast continues the slim-to-wide swing in section 1. The classifier was unsure about barrel (33% confidence, "stage unclear") and flare (42%), so their forecasts follow their recent upward trend. Flare's explanation also shows a weak spot: rule R8 says "never peaked", because its 2025 high has not yet been followed by a fall, so the rules cannot confirm it as a peak. Cargo has a revival window of September 2026 to March 2028. These forecasts cannot be checked yet.

## 6. Label agreement

Run `python -m src.agreement` once `data/labels/overlap_ericka.csv` and `overlap_jomi.csv` (5 styles: skinny, mom, bootcut, wide leg, low rise) are in place. Ericka vs rules: 70.6% of 1,320 months agree, kappa 0.539 (moderate). Jomi vs rules: 89.4% of 1,320 months agree, kappa 0.818 (above average). Ericka vs Jomi: 61.5% of 1,320 months agree, kappa 0.391 (below average). Most disagreements are timing: the rules start a rise later and call the end of a rise Declining or Peak sooner.
