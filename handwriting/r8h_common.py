"""
NeuroTrace Round 8, PART H8 (handwriting): pre-registered rules. Written 2026-11-30, before any Round 8 number
existed. Every choice below is fixed before running; nothing is changed after seeing results, and every result
is reported, including worse ones. No earlier result file is overwritten (checkpoints in
results_cv/_round8_partial; outputs round8_handwriting_*).

Why Round 8: Round 7 left Zham accuracy below the 0.83 goal (spiral 0.786, wave 0.786; AUC 0.856 / 0.887).
High AUC with lower accuracy means the ranking is good and errors come from the decision rule or from using
one drawing per person. Round 8 tests two pre-stated, selection-free fixes. Neither tunes on test folds.

Inputs (unchanged from Round 7): Round 5 strokes-only images, round-4 StratifiedGroupKFold(5) x 3 (seeds 42-44,
sklearn 1.8.0), frozen backbones (EfficientNetV2-B0, EfficientNetV2-S, ConvNeXt-T) + evaluate_cv.head
(StandardScaler + LR C=1, balanced), Round 7 H7.3 nested selection (inner GroupKFold(3), person-level
balanced accuracy). The Round 7 out-of-fold probabilities (h73_<cohort>_reps.npz) are reused as they are.

H8.1  Zham per-person drawing fusion (PRIMARY for Zham).
      Each Zham person has a spiral and a wave drawing. Person score = mean of the two subject log-odds of
      the Round 7 nested SELECTED model, per repeat; repeats averaged as probabilities; threshold 0.5. This is
      the same rule Round 7 pre-stated for HandPD meander + spiral fusion. No new fitting.
      Assumption, stated before running: the Zham folders name people V01..Vnn within each class; the same
      code with the same label in the spiral and wave folders is the same person. The files cannot prove this.
      Every per-drawing model was trained without that person's drawing of the same type (each cohort's own
      person-grouped folds); fusion is an average with no learned weight, so it adds no fitted parameter.
      Also reported (labelled "not a selection-free estimate"): the same fusion for each Round 7 candidate.

H8.2  Nested decision threshold (SECONDARY, all four cohorts and both fusions).
      For each outer training fold: inner GroupKFold(3) by person on the training part; out-of-fold inner
      probabilities of the model that fold selected (same candidate as Round 7); collapse to persons; the
      threshold t is the cut that maximises person-level balanced accuracy over the midpoints between sorted
      unique inner person probabilities (plus 0.5). Ties go to the cut closest to 0.5. The outer test
      probabilities are then shifted to logit(p) - logit(t); repeats are averaged in that shifted log-odds
      space and a person is called PD when the average is >= 0. AUC is reported for the shifted scores too.
      For fusions, each drawing's shifted log-odds are averaged per repeat before the repeat average.

Metrics: person level; accuracy with Clopper-Pearson 95% CI, sensitivity, specificity, AUC with 2000-sample
person bootstrap CI (round4.block). Comparisons with the Round 7 selected model: exact McNemar.
Decision rule for the paper, fixed now: H8.1 is the headline Zham number (pre-stated primary) whatever it
shows; H8.2 is reported as secondary whatever it shows.
"""
import os

from r7h_common import CANDIDATES, N_BOOT, OUT_DIR, REPEATS  # noqa: F401  (shared constants)

PARTIAL = os.path.join(OUT_DIR, "_round8_partial")
os.makedirs(PARTIAL, exist_ok=True)
R7_PARTIAL = os.path.join(OUT_DIR, "_round7_partial")
SUMMARY = os.path.join(OUT_DIR, "round8_handwriting_summary.txt")
METRICS = os.path.join(OUT_DIR, "round8_handwriting_metrics.json")
COHORTS = ("meander", "handpd_spiral", "spiral", "wave")
FUSIONS = {"handpd_fusion": ("meander", "handpd_spiral"), "zham_fusion": ("spiral", "wave")}
N_INNER = 3
