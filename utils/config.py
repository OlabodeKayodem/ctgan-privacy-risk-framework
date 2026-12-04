"""
Single source of truth for every threshold, weight, seed and rule used by the framework.

Nothing in the evaluation pages is hidden: every constant that influences a score or a
verdict is defined here, displayed in the app, and written into the exported report.
Change a value here and every page and the report update together.
"""

RANDOM_SEED = 42

# ---------------------------------------------------------------- Privacy (MIA)
MIA_CALIBRATION_FRACTION = 0.50   # share of records used ONLY to choose the attack threshold
MIA_BOOTSTRAPS = 1000             # bootstrap resamples for confidence intervals
CONFIDENCE_LEVEL = 0.95
MIA_MAX_RECORDS_PER_GROUP = 5000  # cap per group (members / non-members) to bound runtime
MIN_RECORDS_PER_GROUP = 20        # below this the MIA result is refused, not guessed

# Attack advantage = TPR minus FPR of the threshold attack on held-out records.
RISK_HIGH_ADVANTAGE = 0.20
RISK_MODERATE_ADVANTAGE = 0.05

# ---------------------------------------------------------------- Utility weights
WEIGHT_QUALITY = 0.40
WEIGHT_PREDICTIVE = 0.30
WEIGHT_STATISTICAL = 0.30
PREDICTIVE_REPEATS = 3            # evaluation repeats
PREDICTIVE_TEST_SIZE = 0.30
PAIR_TREND_BINS = 10              # equal-width bins used when a numeric column is paired with a categorical one
IMPORTANCE_TOP_K = 5
SDMETRICS_TOLERANCE = 0.02        # largest own-vs-library difference treated as agreement in the cross-check

# ---------------------------------------------------------------- Framework / release rule
DEFAULT_UTILITY_WEIGHT = 0.67     # privacy weight is 1 minus this
RELEASE_MIN_UTILITY = 0.80
RELEASE_MIN_PRIVACY = 0.80

METHODOLOGY_MD = f"""
## Methodology and decision rules

**0. What is (and is not) looked at.** Every score uses only the synthetic *output*. The generator's
internals are never inspected, so CTGAN or any external generator is treated identically. The generator's
settings, library versions and training log are recorded for reproducibility, but they never feed a score.

**1. Train / holdout split.** Real records are split into *members* (used to train CTGAN) and
*non-members* (held out). Identical rows are never allowed to sit on both sides, because an
identical row in the holdout would really be a member. Seed: `{RANDOM_SEED}`.

**2. Distance.** Record-to-record distance is the *Gower distance*: numeric columns contribute
`|a minus b| / range of the real column` (capped at 1), categorical columns contribute 0 if equal
and 1 if different, and the result is the average over all columns (so it lies between 0 and 1).
Categories are never given an artificial order. Members and non-members are measured in the same
coordinate system.

**3. DCR and NNDR.** DCR is the distance from a real record to its nearest synthetic record.
NNDR is `nearest distance / second nearest distance` (if both are 0 the ratio is defined as 1,
because identical copies carry no ratio information). Both are reported for members **and**
non-members, because a DCR value only means something relative to the holdout.

**4. Membership inference attack (MIA).** The attacker scores each real record by
`minus DCR` (closer to the synthetic data means more likely a member). Half of the records
(`{MIA_CALIBRATION_FRACTION:.0%}`) choose the threshold that maximises TPR minus FPR; the other half
is used only for evaluation. There is no trained model: the attack is a single threshold on
a single distance.

**5. Attack advantage** = TPR minus FPR on the evaluation half (this does not depend on the
member/non-member ratio). Privacy preservation score = `1 minus max(0, advantage)`.
Risk level: HIGH if advantage is at least `{RISK_HIGH_ADVANTAGE}`, MODERATE if at least
`{RISK_MODERATE_ADVANTAGE}`, otherwise LOW. Confidence intervals use `{MIA_BOOTSTRAPS}` bootstrap
resamples. Thresholds are conventions chosen for this study, not universal laws.

**6. Statistical fidelity** = average of the available components, each scaled to 0 to 1:
`1 minus mean KS statistic`, `1 minus mean (Wasserstein / real column range)`,
`1 minus mean total variation distance` of categorical columns. P-values are shown but are
never used as scores.

**7. Data quality** = average of two properties. *Column Shapes*: `1 minus KS statistic` per numeric
column and `1 minus total variation distance` per categorical column. *Column Pair Trends*: for two numeric
columns `1 minus |correlation(real) minus correlation(synthetic)| / 2` (Pearson); for any pair involving a
categorical column, `1 minus total variation distance` between the two joint frequency tables (a numeric
column is first cut into `{PAIR_TREND_BINS}` equal-width bins over the real range). Pairs that cannot be
scored (a constant column) are listed with the reason and excluded from the average. These definitions follow
the public SDMetrics documentation and are computed in plain code in `utils/quality_metrics.py`. The SDMetrics
library can be run as an optional cross-check, shown side by side (differences above `{SDMETRICS_TOLERANCE}` are flagged),
and feeds no score. The *validity* score (share of synthetic values inside the real range and inside the real
category set) is informational.

**8. Predictive utility.** Train on real and test on real (TRTR) versus train on synthetic and test on
the same real test set (TSTR), repeated `{PREDICTIVE_REPEATS}` times. When CTGAN was trained with a holdout, the test set is the held-out
non-member records, which the generator never saw (repeat 1 uses all of them, later repeats are bootstrap resamples of them). Otherwise random
splits of the real data are used, which can flatter a generator that memorises. Score =
`1 minus average absolute gap` between TRTR and TSTR. Every model's exact specification is displayed.
*Explanation agreement* (informational) asks whether models trained on synthetic data rely on the same
features as models trained on real data: the Spearman rank correlation of feature importances and the overlap
of the top `{IMPORTANCE_TOP_K}` features, plus the share of test rows on which the two models give the same prediction (the correlation of
their predictions for regression).

**9. Reference baseline.** An *independent-marginals baseline* is built by sampling every column separately
from the training records. It matches single-column distributions exactly but destroys all relationships between
columns. Evaluating it with the same code gives a floor: a result is only impressive if it clearly beats this
baseline on the relationship-sensitive measures, and a privacy result should be read against the baseline's
attack advantage (the noise floor). A *member-copies baseline* (random copies of training records) gives the ceiling.

**10. Composite utility** = weighted average of data quality (`{WEIGHT_QUALITY:.0%}`), predictive
utility (`{WEIGHT_PREDICTIVE:.0%}`) and statistical fidelity (`{WEIGHT_STATISTICAL:.0%}`). A missing component is
dropped and the remaining weights are rescaled. Data quality and statistical fidelity partly measure
the same thing (column shapes), so treat the composite as a summary, not as independent evidence.

**11. Release rule.** Release is recommended only if composite utility is at least
`{RELEASE_MIN_UTILITY:.0%}`, the privacy score is at least `{RELEASE_MIN_PRIVACY:.0%}`, **and** the privacy risk
level is not HIGH. A high utility score can never hide a failing privacy result.
"""
