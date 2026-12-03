# System Design

## 1. Problem

**Question.** Within Google Trends data from 2004 to 2025, do jeans styles rise, fade and come back, and can a system tell (a) where a style is in its lifecycle now, (b) which way it will move over the next 12 months, and (c) whether and when a faded style will return?

The often-quoted "20-year fashion cycle" cannot be tested with Google Trends, which starts in 2004. We therefore measure what 22 years of data can show: the gap between one peak of a style and its next peak, and how styles take over from each other.

**Why AI and not a script.** A fixed formula ("a style returns N years after its peak") ignores the shape of each style's curve; it is our revival baseline. A lookup table cannot name the stage of a style at the current month, because a stage is only obvious in hindsight: at the top of a hill you do not yet know it is the top. The classifier must infer the stage from the past alone, by comparing the curve's recent shape with similar moments in other styles' histories. The rule base must then combine that stage with facts about the style's past to reach a forecast.

### Formal definition

| | |
|---|---|
| Input | For style *i* and month *t*: the monthly series x(i, 2004-01 ... t), values 0–100 |
| Learning task | Classify stage(i, t) ∈ {Rising, Peak, Declining, Dormant} from 8 features computed from x(i, ≤ t) only |
| Labels | Assigned with hindsight by the rules in `docs/labelling_guide.md` (whole curve visible) |
| Reasoning task | From working memory {stage, confidence, cycle facts, trend}, derive by forward chaining: direction ∈ {up, flat, down} for the next 12 months, revival window (start, end) or none, and a business action |
| Evaluation | Leave-one-style-out for the classifier; backtest at cutoffs (main split: learn 2004–2020, check 2021–2025) for the forecasts |

## 2. Data

- **15 jeans styles**, each downloaded by hand from trends.google.com: one search term, Worldwide, custom range 2004-01-01 to 2025-12-31, All categories, Web Search. Monthly values, 264 months per style, 3,960 rows in total. How the styles were chosen: `docs/keyword_selection.md`.
- Plain "jeans" is a **control**: always popular, no cycle expected.
- The range ends in December 2025 because the 2026 data jumped for every item at once in our first downloads (a measurement change, not fashion); including it would also make 2026 the 100 mark and squash every earlier month.
- Google scales each download to its own maximum. Every feature is a ratio of the style's own values, so the scale does not matter, and cutting a series at a cutoff changes nothing.
- **Scope change.** The project first used 33 mixed fashion items. Because Google Trends mixed garments with trend codewords ("y2k", "barbiecore"), we narrowed the scope to jeans styles. The code is the same; only the item list in `src/config.py` changed. The feature set and the direction rules were chosen during the 33-item version and kept unchanged for jeans, so they were not tuned on the jeans data.

## 3. Labels (`src/autolabel.py`, `docs/labelling_guide.md`)

Every month of every style gets one of four stages. The rules are written in the labelling guide and implemented exactly in `autolabel.py`, so labels are consistent and reproducible:

1. **Curve to read:** the 3-month centred average. For strongly seasonal items (yearly pattern correlation ≥ 0.85 and yearly swing ≥ 25% of the average level) the 12-month average is used instead. This rule is in the code, but no jeans style is seasonal enough to trigger it.
2. **Dormant line** = lowest + 25% × (highest − lowest) of that curve.
3. **Hilltop (peak)** = above the dormant line, the highest point within ±18 months, and at least 1.5× the lowest point in the 2 years before it. A hilltop in the last months counts only if the curve has levelled off (last 3 months within 10% of it).
4. **Peak months** = months within 10% of a hilltop's value.
5. **Dormant** = 6+ months under the dormant line. Short bumps between dormant stretches that never become a peak stay Dormant.
6. **Rising / Declining** fill the gaps: towards a peak = Rising, away from a peak = Declining; between two peaks, split at the lowest point.
7. **Always-high items** (never more than 30% below their top) are Peak throughout.

Result: 71 segments; months per stage: Dormant 2,310 · Declining 787 · Rising 775 · Peak 88.

**Human check.** Each of us hand-labels the same 5 overlap styles (skinny, mom, bootcut, wide leg, low rise) without looking at the rule labels or at each other's. `src/agreement.py` reports Cohen's kappa between each person and the rules, and between the two of us.

**Why rule-based labels.** The professor's feedback asked who labels and how. Writing the labelling rules down precisely, and applying them by code, makes the labels reproducible and checkable. The labels may use hindsight (they see the whole curve); the classifier may not. That gap is the reason the classification is a learning problem and not a lookup.

## 4. Features (`src/features.py`)

Eight numbers per style-month, each computed from months up to and including that month only:

| Feature | Meaning |
|---|---|
| `year_level` | last 12 months' average ÷ the best 12-month average so far |
| `range_pos` | where the 3-month average sits between the lowest and highest level so far (0–1) |
| `slope12` | change per month over the last 12 months, as a share of the best level so far |
| `slope36` | change per month of the yearly average over the last 3 years |
| `ratio12` | current level ÷ the best month of the last 12 months |
| `years_since_max` | years since the best month so far |
| `volatility` | month-to-month jumpiness over the last year |
| `seasonality` | correlation of this year's month-to-month changes with last year's |

Rows start in 2005-01 (a year of history is needed): 3,780 rows.

**Change from the proposal.** The proposal listed `level`, `slope3` and `accel` instead of `year_level`, `range_pos` and `slope36`. In the 33-item version, the new set raised leave-one-item-out macro-F1 from 0.36 to 0.45. The new features describe a style's position within its own history and its slow trend, which is what separates Dormant from Rising and Declining.

## 5. k-NN classifier (`src/knn.py`), the core technique

- `fit`: stores the training rows and each feature's mean and standard deviation; features are z-scored so no feature dominates the distance.
- `neighbours`: Euclidean distance from each new row to every training row (vectorised with the identity |a−b|² = |a|² + |b|² − 2a·b, in chunks to save memory), keeps the k closest.
- `vote`: majority vote; confidence = the share of the k neighbours that agree; ties go to the stage whose neighbours are closer in total.
- k is chosen from {1, 3, 5, 7, 9, 11, 15, 21, 31} by an inner 4-fold cross-validation over training styles only (maximising macro-F1).
- Written with numpy only. scikit-learn's `KNeighborsClassifier` is used only in the evaluation, as a correctness check: the two agree on 98.9% of predictions (differences come from tie-breaking).

## 6. Cycle analysis (`src/cycles.py`)

- **Over the full data** (research question): peaks are found with the labelling rule, and the gap between consecutive peaks of the same style is measured. Output: `results/tables/peaks.csv`, `revival_gaps.csv`, `results/figures/gap_distribution.png`.
- **At a given month** (facts for the rules, past only): a peak is *confirmed* once at least 6 months have passed and the curve has dropped to 80% of the peak or lower. Facts: number of confirmed peaks, last peak, months since it, how deep the curve fell after it, whether it went dormant after it, the style's own average gap (2+ peaks), seasonality, and the gap quartiles pooled over all styles (from data before the cutoff only).

## 7. Rule-based forecaster (`src/rules.py`), forward chaining

Working memory is a dictionary of facts. The engine repeatedly fires the first rule (in the listed order) whose conditions all hold and that has not fired yet, adds its conclusions, and starts again from the top, until no rule can fire. A fact, once set, is never overwritten, so earlier rules take priority. Every firing is recorded with its reason; the trace is the explanation printed with every forecast.

| Rule | If | Then |
|---|---|---|
| R0 too little data | last 12 months average < 1 | uncertain, direction flat, "too few searches to judge" |
| R1 low confidence | k-NN confidence < 0.5 | uncertain |
| R2 confident | k-NN confidence ≥ 0.5 | not uncertain |
| R3 gap from own history | 2+ confirmed peaks | usual gap = own average gap ± 25% |
| R4 gap from other styles | exactly 1 confirmed peak, pooled gaps known | usual gap = pooled quartiles |
| R5 revival in progress | Rising, peaked before, went dormant after that peak | "revival in progress", direction up, window = next 24 months |
| R6 revival due | Dormant or Declining, peaked before, usual gap known, not yet past it | "faded, revival expected", window = last peak + usual gap |
| R7 revival overdue | Dormant or Declining, peaked before, past the usual gap | "faded, overdue: no revival expected soon" |
| R8 never peaked | Dormant, no confirmed peak | "no revival to expect" |
| R9 revival soon means up | revival window starts within 12 months | direction up |
| R10 seasonal upswing | Rising, seasonal, 3-year slope ≤ 0 | direction flat, "seasonal upswing, not a lasting trend" |
| R11 rising | Rising, trusted, last year's trend not down | direction up |
| R12 at peak | Peak, trusted | direction flat, "expect it to level off" |
| R13 declining | Declining, trusted, last year's trend down | direction down, "fading" |
| R14 dormant has a floor | Dormant, trusted, last year's trend not up | direction flat |
| R15 unsure stage | uncertain | "stage unclear: watch" |
| R16 follow the trend | no direction yet | direction = last year's trend |
| R17–R19 actions | direction up / down / flat | stock up / reduce stock / hold |

**How the classifier feeds the rules.** The stage and its confidence are facts in working memory. Most rules test the stage (R5–R14); R1/R2 decide whether the stage is trusted at all. Without the classifier, the rule base cannot tell "revival in progress" from "revival due", "fading" or "at its peak".

**How the direction rules were set.** A first version used the stage alone (Rising → up, Peak → down, …). On the development cutoffs (December 2008–2011, in the 33-item version) this was worse than following the recent trend. Rules R11–R14 were then set from a table of stage × last year's trend × what happened next, built only from those development cutoffs. They were not changed for the jeans data.

## 8. Evaluation design

- **Classifier:** leave-one-style-out cross-validation. Each of the 15 styles is held out in turn, k is chosen on the other 14, and every month of the held-out style is predicted. Measures: accuracy, macro-F1, F1 per stage, confusion matrix. Baselines: majority stage; a slope rule (12-month slope up / down / flat; flat in the top quarter of the range = Peak; its thresholds were set to their best values on the 33-item data, which flatters it); scikit-learn k-NN (correctness check).
- **Backtest:** at a cutoff, every series is cut, training labels are re-made from the cut series by the same rules, the last 12 months before the cutoff are left out of training (their labels are not settled), k and the pooled gaps are computed from the cut data, and each style gets a forecast. **Main split: December 2020** (learn 2004–2020, check 2021–2025, as our professor suggested). Cutoffs in December 2015 and 2018 add more forecasts: 45 in total. Direction is also checked at every December 2008–2024; 2008–2011 is the development set.
  - Direction: average of the next 12 months vs the last 12 months (±10% = flat). Baseline: persistence (the last 12 months vs the 12 before).
  - Revival: for styles with a confirmed peak before the cutoff, a revival is a later peak at least half as high as the last one, up to 2025-12. A window is a hit if that peak falls inside it ±6 months. Baseline: fixed gap (last peak + pooled gap quartiles, from data before the cutoff).
- **Named test cases:** 15 style-cutoff pairs fixed in `src/config.py` before running the backtest (9 normal, 4 edge, 2 failure).
- **2026 forecast:** `src/forecast_2026.py` forecasts every style from all data up to December 2025, with the classifier trained on the other styles only. These forecasts cannot be checked yet.

## 9. Known limitations

- **The first peak of early-2000s styles is cut off.** Low rise, flare and bootcut jeans were already popular when Google Trends starts in January 2004, so their first peak is at or before the start of the data. The system cannot see it, so it cannot measure their return as a revival.
- **Few repeat peaks.** Only 4 of the 15 styles peaked twice or more within 2004–2025, giving 5 peak-to-peak gaps. The cycle-length estimate and the revival rules rest on very little data.
- **Peak is rare and short:** 88 of 3,960 months (2.2%), and only certain in hindsight. The classifier almost never detects it.
- **Labels judge "low" against the whole 2004–2025 range;** the classifier only sees the range so far. Early Dormant months of styles that became big later are hard to recognise.
- **Styles overlap.** "High waisted" describes the rise of many cuts (mom, straight, wide leg); "jeans" includes every style. Searches for one term partly measure the others.
- **Google Trends shows search interest, not purchases,** and values are relative to each term's own maximum.
