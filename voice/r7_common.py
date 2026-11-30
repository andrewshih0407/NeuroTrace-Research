"""Round 7 PART V7 (voice) shared pieces. Written 2026-11-28, before any Round 7 voice number existed.

All Round 6 rules still apply: split by PERSON, StratifiedGroupKFold(5) x 3 (seeds 42-44), everything
that learns is fit inside the training fold, report every number, never overwrite earlier files.

PRE-STATED CHOICES WHERE THE ROUND 7 PLAN IS SILENT (fixed before running)
Recordings
  The Round 6 file set of each task (V2 near-duplicates removed; files the extractor rejected stay out).
  Secondary fusion task "dialogue_pd_vs_hc" = every KCL SpontaneousDialogue file (no V2 drops existed).
Windowing (all candidates)
  librosa.load(sr=None, mono). ReadText: the first 33 s are dropped first (as the Round 6 extractor does).
  Silence trimming = librosa.effects.trim(top_db=30) on leading/trailing silence only.
  Windows = consecutive non-overlapping 1.0 s blocks from the trimmed start; the remainder (< 1.0 s) is
  dropped. A recording with no full window contributes nothing (counted and reported).
Features per window
  V-A  extract_features_for_file (neurotrace_rerun.py, loaded verbatim) applied to the window samples; the
       function's librosa.load is served the window instead of a file. Window "duration" is 1.0 for all.
  V-B  Praat via parselmouth on the window at native rate. Pitch range 75-500 Hz (Praat cc defaults).
       jitter local/RAP/PPQ5 (0,0,0.0001,0.02,1.3); shimmer local/APQ3/APQ11 (0,0,0.0001,0.02,1.3,1.6);
       HNR = mean of To Harmonicity (cc) (0.01, 75, 0.1, 1.0); CPPS = PowerCepstrogram (60, 0.002, 5000, 50)
       + Get CPPS (yes, 0.02, 0.0005, 60, 330, 0.05, Parabolic, 0.001, 0.05, Exponential decay, Robust);
       (amended before any feature was extracted: "Robust slow" took 12.3 s per window, about 17 h in all;
       "Robust" takes 0.13 s and gave 20.85 vs 21.13 dB on the timing window);
       F0 mean/SD (Hz) of voiced frames; F1-F3 = mean of To Formant (burg) (0, 5, 5500, 0.025, 50).
       Undefined values (e.g. unvoiced window) are NaN and are imputed by a median imputer fit in the
       training fold. Vowel tasks (fourclass_vowels, vowels_pd_vs_hc) also get dataset-2.csv jitter,
       shimmer, HNR, SHR of the window's record (record = file stem before "_"), the same for every window.
  V-C  opensmile eGeMAPSv02 Functionals (88) on the window at native rate.
  V-D  facebook/wav2vec2-base and microsoft/wavlm-base-plus, window resampled to 16 kHz, each model's own
       published feature extractor; hidden states mean-pooled over time from the final layer (12) and the
       middle layer (6): four embedding sets, each its own candidate. Frozen weights, GPU.
  V-E  V-B concatenated with V-C.
Candidate families and grids (classifier always after a StandardScaler, imputer first where NaN can occur)
  VA_svm, VB_svm, VC_svm, VE_svm: RBF SVC(probability=True, random_state=42), Round 6 grid
      C {0.1, 1, 10, 100} x gamma {scale, 0.001, 0.01, 0.1}
  VB_lr, VC_lr, VE_lr: LogisticRegression(max_iter=5000), C {0.1, 1, 10}
  VD_<model>_<layer>_lr (4 families): LogisticRegression(max_iter=5000), C {0.01, 0.1, 1}
  No class weighting (as Round 6). Binary threshold 0.5 on P(PD); four-class argmax.
Model selection (the Round 7 rule)
  Every (family, grid point) is one configuration. On each outer training fold an inner GroupKFold(3)
  (persons, as Round 6) gives inner out-of-fold window probabilities for every configuration; person score
  = mean window probability; metric = person-level balanced accuracy. The configuration with the highest
  inner balanced accuracy is the fold's "selected model"; ties go to the earlier family in the list above,
  then the earlier grid point. It is refit on the whole outer training fold and scores the outer test fold.
  Each family's own outer-CV result uses the best configuration within that family by the same inner
  comparison; it is reported as "not a selection-free estimate".
  Person score in the outer test fold = mean window probability over all windows of all the person's
  recordings in that task; final person score = mean over the 3 repeats.
Unsegmented V-A = the Round 6 V5 SVM result (identical features, model, folds), quoted from round6 metrics.
Fusion (secondary): text_pd_vs_hc (ReadText) and dialogue_pd_vs_hc, each by the selected-model procedure;
  per repeat, person log-odds averaged over the two tasks for persons present in both, then probabilities
  averaged over repeats. Each task's out-of-fold score comes from a model that never saw that person.
Confound checks for the selected model of each task
  (1) the Round 6 conditions-only AUC (V6a), quoted; (2) the per-fold selected configuration refit with
  duration/RMS/loudness-type features removed: V-A drops duration, rms_mean, rms_std; V-C drops every
  eGeMAPS feature whose name starts with "loudness" or "equivalentSoundLevel"; V-E drops the same V-C
  set; V-B has no such feature (refit unchanged, reported as such); V-D has none (each window is
  normalised by the model's feature extractor when that extractor normalises; reported as not applicable).
  The family's grid is re-searched by the same inner CV inside the training fold for the reduced features.
"""
from __future__ import annotations

import numpy as np

from common import CKPT, DATA, RESULTS  # noqa: F401  (re-exported for the r7 scripts)

R7_CKPT = CKPT / "round7"
R7_CKPT.mkdir(parents=True, exist_ok=True)
FEATURE_DIR = R7_CKPT / "features"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY = RESULTS / "round7_voice_summary.txt"
METRICS = RESULTS / "round7_voice_metrics.json"

WIN_S = 1.0
TRIM_DB = 30
READTEXT_SKIP_S = 33.0
SR_SSL = 16000
SSL_MODELS = {"w2v": "facebook/wav2vec2-base", "wavlm": "microsoft/wavlm-base-plus"}
SSL_LAYERS = {"final": 12, "mid": 6}

SVM_C = (0.1, 1, 10, 100)
SVM_GAMMA = ("scale", 0.001, 0.01, 0.1)
LR_C_HANDCRAFT = (0.1, 1, 10)
LR_C_SSL = (0.01, 0.1, 1)

VB_PRAAT_NAMES = ["jitter_local", "jitter_rap", "jitter_ppq5", "shimmer_local", "shimmer_apq3",
                  "shimmer_apq11", "hnr", "cpps", "f0_mean", "f0_sd", "f1_mean", "f2_mean", "f3_mean"]
VB_DATASET_NAMES = ["ds_jitter", "ds_shimmer", "ds_HNR", "ds_SHR"]
VOWEL_TASKS = ("fourclass_vowels", "vowels_pd_vs_hc")
PRIMARY_TASKS = ("fourclass_vowels", "ahh_pd_vs_hc", "vowels_pd_vs_hc", "text_pd_vs_hc")
FUSION_TASK = "dialogue_pd_vs_hc"
VA_DROP = ("duration", "rms_mean", "rms_std")
VC_DROP_PREFIXES = ("loudness", "equivalentSoundLevel")

FAMILIES = ["VA_svm", "VB_svm", "VB_lr", "VC_svm", "VC_lr",
            "VD_w2v_final_lr", "VD_w2v_mid_lr", "VD_wavlm_final_lr", "VD_wavlm_mid_lr",
            "VE_svm", "VE_lr"]


def family_grid(family: str) -> list[dict]:
    if family.endswith("_svm"):
        return [{"C": c, "gamma": g} for c in SVM_C for g in SVM_GAMMA]
    if family.startswith("VD_"):
        return [{"C": c} for c in LR_C_SSL]
    return [{"C": c} for c in LR_C_HANDCRAFT]


def family_features(family: str) -> str:
    """Feature-set key of a family: VA, VB, VC, VE or the VD embedding name."""
    if family.startswith("VD_"):
        return family[3:-3]            # e.g. w2v_final
    return family[:2]


def json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)
