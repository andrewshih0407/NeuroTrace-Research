# NeuroTrace: screening for Parkinson's disease from handwriting and voice

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11.9](https://img.shields.io/badge/python-3.11.9-blue.svg)
![scikit-learn 1.8.0 pinned](https://img.shields.io/badge/scikit--learn-1.8.0%20pinned-orange.svg)
![Pre-registered rounds](https://img.shields.io/badge/analysis-pre--registered%20%2B%20hash--locked-green.svg)

**Authors:** Andrew Shih, Luis Cruz-Mondragon. **Contributor:** Jerrin Moore. **Mentor:** Dr. Veronica Santini.

NeuroTrace asks one question: can a machine-learning model tell people with Parkinson's disease (PD) from
healthy controls using a simple drawing (a spiral, wave or meander) or a short voice recording?

This repository holds the full code and every result file behind the NeuroTrace research paper. Ten
analysis rounds are included, the failed ones as well as the ones that worked. The aim is that a judge,
reviewer or another student can check every number instead of trusting it.

> **Not a medical device.** NeuroTrace is a research project. Its models are not validated for clinical use
> and must not be used to diagnose anyone.

---

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Why this project matters](#why-this-project-matters)
3. [How the results were validated](#how-the-results-were-validated)
4. [Detailed results](#detailed-results)
5. [What did not work, and what was removed](#what-did-not-work-and-what-was-removed)
6. [Research timeline (Rounds 4-10)](#research-timeline-rounds-4-10)
7. [Data sources](#data-sources)
8. [Repository layout](#repository-layout)
9. [Reproducing the results](#reproducing-the-results)
10. [Where each paper table and figure comes from](#where-each-paper-table-and-figure-comes-from)
11. [Known limitations](#known-limitations)
12. [Citation, license and acknowledgments](#citation-license-and-acknowledgments)

---

## Results at a glance

All numbers are **per person**, **out-of-fold**, from person-split cross-validation: no person's data are
ever in both training and testing. Brackets are 95% bootstrap confidence intervals.

| Task | Dataset | People (PD / HC) | AUC [95% CI] | Accuracy | Permutation p (1000 perms) |
|---|---|---|---|---|---|
| Meander drawing | HandPD | 92 (74 / 18) | **0.926** [0.814, 0.991] | 0.913 | 0.001 |
| Spiral + wave drawings | Zham et al. | 28 (15 / 13) | **0.913** [0.791, 0.990] | 0.821 | 0.002 |
| English reading speech | MDVR-KCL | 37 (16 / 21) | **0.946** [0.864, 0.997] | 0.892 | 0.001 |
| Reading + dialogue speech | MDVR-KCL | 36 (15 / 21) | **0.902** [0.778, 0.997] | 0.833 | 0.001 |

All four permutation tests stay significant after Holm correction (adjusted p = 0.004).

**External tests (a model frozen on one dataset, scored on a dataset it never saw):**

| Frozen model | External dataset | Result | Verdict |
|---|---|---|---|
| Zham spiral model | UCI tablet spirals (25 PD / 15 HC) | AUC **0.824** [0.682, 0.934], p = 0.0004 | Transfers (pre-registered primary test) |
| KCL English reading model | Italian Parkinson's Voice and Speech (17 PD / 21 HC) | AUC 0.759 [0.583, 0.904] | Partly through recording conditions, so reported as a limitation |

---

## Why this project matters

- **Cheap and fast.** Parkinson's is usually diagnosed by a specialist through a clinical exam. A spiral on
  paper or a 30-second reading takes minutes, needs no lab equipment, and could flag people for referral.
- **Honest about shortcuts.** Small medical-AI datasets often hide shortcuts: duplicated patients, scanner or
  microphone differences that line up with the label, or evaluation splits that leak a person into both
  training and testing. A large part of this project looks for those shortcuts and removes them. The audits
  found several and are reported as results in their own right
  (see [What did not work](#what-did-not-work-and-what-was-removed)).
- **Rules before results.** Every round's analysis plan was fixed before its first number existed. Later
  rounds also hash-locked the analysis script, so any edit after the fact is detectable.
- **External validation.** The handwriting model was tested on an independent tablet dataset from another
  lab, and it transferred (AUC 0.824).

---

## How the results were validated

### 1. Person-level evaluation
- **Split by person:** `StratifiedGroupKFold(5)`, repeated 3 times (seeds 42, 43, 44). Every fold builder
  asserts that no person appears in both training and testing, and stops if one does.
- **Everything is fit inside the training fold:** scalers, imputers, classifiers, hyperparameters, decision
  thresholds and even the choice of model (nested selection).
- **Scored per person:** a person's drawings or recordings are combined into one score per person.

### 2. Pre-registration and hash locks
- **Rules first:** each round's rules are in the module docstring of its main script, dated, and written
  before any result of that round existed.
- **Amendments:** any change made before running is listed as a dated amendment with its reason.
- **Hash locks:** for Rounds 9b, 10 and 10d, the script's SHA-256 was saved to a `*_rules_hash.txt` file before
  anything ran. The script stops if it was edited after hashing.

### 3. Reproduction gates
- **Earlier results first:** each round reproduces an earlier saved result exactly before doing anything new.
  For example, Round 10 reruns the Round 6 four-class SVM and requires 51/83 and AUC 0.802.
- **Permutation gates:** every permutation test first checks that its observed AUC matches the saved value.
- **No overwriting:** report scripts refuse to write over an earlier result file.

### 4. Statistical evidence
- **1000-permutation tests:** labels are shuffled and the *whole* pipeline is rerun per permutation.
  The real AUC beats every one of the 1000 shuffles for meander, KCL reading and reading + dialogue. For
  Zham spiral + wave it beats all but one.
- **Learning curves:** performance rises with more training people, as expected from a real signal
  (KCL reading: 0.884 with 25% of people, 0.946 with all).
- **Calibration and clinical usefulness:** Brier scores beat the prevalence-only baseline on every main
  result (HandPD meander 0.064 vs 0.157). Decision curves are in the paper evidence files.
- **Class-balance floors:** every accuracy is shown next to the "always guess the majority class" floor.

### 5. Confound audits
- **Duplicate detection:** SHA-1 and perceptual hashing for drawings, log-mel correlation for audio.
- **Conditions-only models:** models given only recording conditions, with no speech content.
- **Silence-only tests:** the voice model is fed only the silent parts of recordings.
- **Leaky vs grouped CV:** shows how much a record-level split inflates accuracy.

---

## Detailed results

### Handwriting (Rounds 7-8, person level, threshold 0.5)

| Cohort | n (PD / HC) | AUC [95% CI] | Acc | Sens | Spec | Bal. acc | Majority floor |
|---|---|---|---|---|---|---|---|
| HandPD meander | 92 (74 / 18) | 0.926 [0.814, 0.991] | 0.913 | 0.973 | 0.667 | 0.820 | 0.804 |
| HandPD spiral | 92 (74 / 18) | 0.872 [0.759, 0.964] | 0.891 | 0.946 | 0.667 | 0.806 | 0.804 |
| HandPD meander + spiral | 92 (74 / 18) | 0.914 [0.804, 0.987] | 0.924 | 0.986 | 0.667 | 0.827 | 0.804 |
| Zham spiral | 28 (15 / 13) | 0.856 [0.693, 0.969] | 0.786 | 0.733 | 0.846 | 0.790 | 0.536 |
| Zham wave | 28 (15 / 13) | 0.887 [0.733, 0.990] | 0.786 | 0.733 | 0.846 | 0.790 | 0.536 |
| Zham spiral + wave (fusion) | 28 (15 / 13) | 0.913 [0.791, 0.990] | 0.821 | 0.667 | 1.000 | 0.833 | 0.536 |

HandPD is 80% PD, so balanced accuracy is the fairer summary there.

### Voice (Round 8, person level)

| Task | n (PD / HC) | AUC [95% CI] | Acc | Sens | Spec |
|---|---|---|---|---|---|
| KCL reading | 37 (16 / 21) | 0.946 [0.864, 0.997] | 0.892 | 0.750 | 1.000 |
| KCL dialogue | 36 (15 / 21) | 0.851 [0.698, 0.978] | 0.778 | 0.600 | 0.905 |
| KCL reading + dialogue | 36 (15 / 21) | 0.902 [0.778, 0.997] | 0.833 | 0.667 | 0.952 |
| Sustained /a/ (phone recordings) | 81 (40 / 41) | 0.779 [0.673, 0.874] | 0.716 | 0.775 | 0.659 |
| Synthetic vowels | 44 (22 / 22) | 0.440 [0.275, 0.619] | 0.523 | 0.545 | 0.500 |

### Permutation tests and learning curves (Round 10a)

| Model | Observed AUC | Null mean | Null 95th pct | Null max | p | Holm p |
|---|---|---|---|---|---|---|
| HandPD meander | 0.926 | 0.489 | 0.643 | 0.779 | 0.001 | 0.004 |
| Zham spiral + wave | 0.913 | 0.505 | 0.723 | 0.923 | 0.002 | 0.004 |
| KCL reading | 0.946 | 0.489 | 0.693 | 0.857 | 0.001 | 0.004 |
| KCL reading + dialogue | 0.902 | 0.491 | 0.709 | 0.857 | 0.001 | 0.004 |

| Learning curve (person AUC, mean +/- SD) | 25% of people | 50% | 75% | 100% |
|---|---|---|---|---|
| Zham fusion | 0.837 +/- 0.046 | 0.856 +/- 0.010 | 0.913 +/- 0.030 | 0.913 |
| HandPD meander | 0.903 +/- 0.027 | 0.914 +/- 0.017 | 0.927 +/- 0.013 | 0.926 |
| KCL reading | 0.884 +/- 0.024 | 0.911 +/- 0.027 | 0.928 +/- 0.009 | 0.946 |

### External test: handwriting (Round 10d, hash-locked)
- **Setup:** the Zham spiral model was frozen and scored on the UCI tablet spirals. UCI records pen
  coordinates, so each drawing was rendered to an image first. The line thickness was fixed beforehand by
  matching ink coverage, without looking at labels.
- **Leakage check:** no UCI drawing matches any training image (0 MD5 matches).
- **Primary (static spirals):** AUC **0.824** [0.682, 0.934], one-sided p = 0.0004, 25 PD / 15 HC.
  **Verdict: transfers.**
- **Secondary, dynamic spirals:** AUC 0.696.
- **Secondary, all 61 PD:** AUC 0.836.
- **Sensitivity check:** a post-hoc line-thickness sensitivity figure is included and labelled post hoc.

### External test: voice (Rounds 9, 9b, 10b)
- **E1:** the frozen English KCL reading model on Italian reading (PD vs elderly controls) scored AUC 0.759.
- **Round 9b (hash-locked):** fed *only the silent parts* of the Italian recordings, the same model still
  scored 0.706. Inside the Italian cohort, silence alone separates the groups (AUC 0.99). The verdict:
  **"E1 transfers but partly through recording conditions."**
- **Round 10b:** a condition-robust voice model kept its KCL performance (AUC 0.905 vs 0.946) and stopped
  relying on silence (0.565). It did **not** transfer to the Italian data (0.479). That test is exploratory,
  because the Italian data had already been seen.

---

## What did not work, and what was removed

These negative results are part of the scientific contribution:

- **NewHandPD is mostly copies of HandPD:**
  - 36 of 66 people are byte-identical copies of HandPD subjects.
  - Several "different" patients are copies of each other.
  - After deduplication, only 2 PD subjects remain, so external AUC on NewHandPD is uninformative.
- **Scan style lines up with the label in NewHandPD.** Healthy subjects were scanned on white paper with a
  grey pen. Patients were scanned blue-tinted with a blue pen.
- **The Figshare four-class vowels are synthetic.** They are synthesized replicas, not patient recordings.
  The original notebook also trained on both the noisy and the clean copy of each file (251 near-duplicate
  pairs, removed in Round 6).
- **Vowel signal did not survive acquisition normalization (Round 10).**
  - After loudness and length normalization, PD vs HC on the synthetic vowels fell to chance (AUC 0.506).
  - The four-class accuracy dropped from 51/83 to 31/83 (McNemar p = 0.0012).
  - KCL reading kept its signal (AUC 0.848-0.881).
- **Leaky vs grouped evaluation.** Record-level splits inflate scores. The Round 6 audit shows by how much.
- **The Italian voice test is confounded by recording sessions,** as described above.

---

## Research timeline (Rounds 4-10)

| Round | Question | Key outcome |
|---|---|---|
| 4 | Do HandPD spirals and meander + spiral fusion work? Is NewHandPD a valid external test? | NewHandPD found to be mostly HandPD copies |
| 5 | Does the model use the pen strokes or the background? | Strokes-only images and attribution maps |
| 6 | Full confound audit of handwriting (H1-H5) and voice (V0-V9) | Synthetic vowels identified; duplicates removed; leaky CV quantified |
| 7 | Nested model selection over several backbones; voice feature sets (Praat, openSMILE, wav2vec2) | Selection-free nested estimates |
| 8 | Zham spiral + wave fusion; one fixed voice model per task | Main paper results (table above) |
| 9 | External voice test on the Italian dataset | AUC 0.759, flagged for conditions |
| 9b | Does the frozen voice model use speech or recording conditions? (hash-locked) | Partly conditions |
| 10 | 1000-permutation tests, learning curves, normalized voice, robust voice model | All main results p <= 0.002 |
| 10d | External handwriting test on UCI tablet spirals (hash-locked) | AUC 0.824, transfers |

---

## Data sources

**No data are redistributed in this repository.** Download each dataset from its source.

| Dataset | Use | Source |
|---|---|---|
| HandPD (meander, spiral) | handwriting | Pereira et al.; https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/ |
| NewHandPD | handwriting (audit) | same site as HandPD |
| Zham spiral and wave drawings | handwriting | Zham et al. 2017; Kaggle `kmader/parkinsons-drawings` |
| UCI Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet | handwriting (external test) | Isenkul, Sakar, Kursun 2014; UCI dataset 395, doi:10.24432/C5Q01S |
| Synthetic vowels (HC / PD / PSP / MSA) | voice | Figshare, doi:10.6084/m9.figshare.7628819 |
| Voice samples (sustained /a/) | voice | Figshare, doi:10.6084/m9.figshare.23849127 |
| MDVR-KCL (reading, dialogue) | voice | Zenodo, doi:10.5281/zenodo.2867216 (zip MD5 98c51bdd2b092b93f8bb038dea4505fa) |
| Italian Parkinson's Voice and Speech | voice (external test) | IEEE DataPort, doi:10.21227/aw6b-tg17 (CC BY 4.0) |

Unzip archives with Python's `zipfile`, with path checks.

---

## Repository layout

```
handwriting/
  common/                 shared data loading, image prep, CNN backbones, metrics
  round4*.py, round5*.py  Rounds 4-5
  r5_*.py, r6_*.py        stroke attribution and the Round 6 confound audit (H1-H4)
  r7h_*.py, r8h_*.py      nested model selection (R7) and spiral + wave fusion (R8)
  paper_*.py              paper evidence: ROC, calibration, permutation tests, learning curves
  r10d_*.py               external UCI tablet-spiral test
  run_all_round*.ps1      one-command rerun of each round
  requirements-round*.txt pinned environments
  REPRODUCE.md            detailed reproduction guide (run times, checkpoints, built-in checks)
voice/
  neurotrace_rerun.py     Round 6 feature extractor
  v0_*.py ... v9_*.py     Round 6 voice audit (data identity, duplicates, leaky vs grouped CV)
  r7_*.py, r8_voice.py    Round 7 feature sets and the Round 8 fixed voice models
  r9_*.py, r9b_check.py   Italian external test and the speech-vs-conditions check
  r10_normalized.py       acquisition-normalized voice test
  r10b_robust.py          condition-robust voice model
results/
  handwriting/            round*_summary.txt, round*_metrics.json, rules-hash files
  handwriting_paper/      master table, permutation nulls, learning curves
  voice/                  voice round summaries, metrics and rules-hash files
PACKAGE_REPORT.json       how this package was built from the working folders (path replacements)
```

---

## Reproducing the results

### Environment
- **Python 3.11.9.**
- **scikit-learn 1.8.0 is pinned:** fold assignment changes with its version. A Round 4 run on 1.5.2 failed
  its reproduction check because of this.
- **GPU:** optional. It only speeds up wav2vec2 and the torch CNN features. TensorFlow/Keras work runs on CPU.

```
python -m venv .venv-round6
.venv-round6\Scripts\python -m pip install -r handwriting/requirements-round7.txt
pip install statsmodels==0.15.0      # needed only by Round 9b
```

### Folder setup
The scripts expect the original working layout. Set the environment variable `DATA_ROOT` to a folder holding:

```
DATA_ROOT/handwriting/   = this repo's handwriting/ scripts + data/ + results_cv/ + .venv-round6/
DATA_ROOT/neurotrace/    = neurotrace_rerun.py + voice_audit/{scripts (this repo's voice/), data, results, checkpoints}
```

Absolute personal paths in the original code were replaced by `DATA_ROOT` (see `PACKAGE_REPORT.json`). Two
hash-locked scripts are copied byte-for-byte so their SHA-256 still matches the recorded hash:
`voice/r9b_check.py` and `voice/r10_normalized.py`.

### Running each round
From `DATA_ROOT/handwriting` in PowerShell:

```
powershell -ExecutionPolicy Bypass -File run_all_round6.ps1
powershell -ExecutionPolicy Bypass -File run_all_round7.ps1
powershell -ExecutionPolicy Bypass -File run_all_round8.ps1
powershell -ExecutionPolicy Bypass -File run_all_round9.ps1
powershell -ExecutionPolicy Bypass -File run_all_round10.ps1 -Part all
```

- **Rounds 4 and 5:** run `python round4.py`, `python round4_report.py`, `python round5.py` and
  `python round5_report.py` from the handwriting folder.
- **Round 10d:** run `python r10d_uci_spiral.py`, then `python r10d_figure.py`.
- **Details:** `handwriting/REPRODUCE.md` gives run times, checkpoint folders and the built-in reproduction checks.

---

## Where each paper table and figure comes from

| Paper item | Script | Result file |
|---|---|---|
| Handwriting main table (HandPD, Zham) | `handwriting/r7h_run.py`, `r8h_run.py`, `r8h_report.py` | `results/handwriting/round7_handwriting_*`, `round8_handwriting_*` |
| Voice main table (KCL, Figshare) | `voice/r8_voice.py` | `results/voice/round8_voice_*` |
| ROC, calibration and decision curves; master table (fig p1-p4) | `handwriting/paper_evidence.py` | `results/handwriting_paper/paper_evidence_summary.txt` |
| Permutation nulls, ROC bands, confusion matrices, Grad-CAM (fig p5-p8) | `handwriting/paper_figures2.py`, `paper_permutation.py`, `voice/paper_permutation_voice.py` | `results/handwriting_paper/permutation_*.json` |
| 1000-permutation tests, learning curves (Round 10a) | `handwriting/paper_round10_hw.py`, `voice/paper_round10_voice.py` | `results/handwriting_paper/permutation1000_*.json`, `learning_curve_*.json` |
| Round 6 confound audit | `voice/v0_extract.py` ... `v9_figures.py`; `handwriting/r6_*.py` | `results/voice/round6_voice_*`, `results/handwriting/round6_handwriting_*` |
| External Italian test (E1-E4) and silence diagnostic | `voice/r9_external.py`, `r9_diag_silence.py`, `r9_figure.py` | `results/voice/round9_external_*` |
| Speech vs recording conditions (Round 9b) | `voice/r9b_check.py` | `results/voice/round9b_check_*`, `round9b_rules_hash.txt` |
| Acquisition-normalized voice test (Round 10 Part A) | `voice/r10_normalized.py` | `results/voice/round10_normalized_*`, `round10_rules_hash.txt` |
| Condition-robust voice model (Round 10b) | `voice/r10b_robust.py` | `results/voice/round10b_robust_*` |
| External UCI tablet-spiral test (Round 10d) | `handwriting/r10d_uci_spiral.py`, `r10d_figure.py` | `results/handwriting/round10d_uci_*`, `round10d_rules_hash.txt` |

---

## Known limitations

- **Rounds 1-8 reused the same people.** Each round's rules were fixed before it ran, but later rounds were
  designed knowing earlier results. The within-cohort scores are therefore somewhat optimistic. External
  tests are the honest check.
- **Small cohorts.** The Zham set has 28 people and KCL has 37, so the confidence intervals are wide.
- **HandPD class balance.** 74 of the 92 people have PD, so specificity (0.667) rests on 18 controls.
- **Zham fusion assumes** that the same code in the spiral and wave folders is the same person. The files
  cannot confirm this.
- **Italian voice test** is confounded by recording sessions, as described above.
- **No combined handwriting + voice result.** No dataset has both from the same people, so none is claimed.
- **Not clinically validated.** No prospective study and no regulatory review has been done.

---

## Citation, license and acknowledgments

If you use this code, please cite it (see `CITATION.cff`, or GitHub's "Cite this repository" button):

```
Shih, A., & Cruz-Mondragon, L. (2026). NeuroTrace: screening for Parkinson's disease from handwriting and
voice [Computer software]. https://github.com/andrewshih0407/NeuroTrace-Research
```

**License:** MIT, see [`LICENSE`](LICENSE). The datasets keep their own licenses; check each source before use.

**Acknowledgments:** Dr. Veronica Santini (mentor), Jerrin Moore (contributor), and the creators of every
dataset listed above, who made this work possible by sharing their data.
