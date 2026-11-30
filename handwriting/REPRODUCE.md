# Reproducing NeuroTrace Rounds 6 and 7

This file explains how to rerun every number in the Round 6 and Round 7 summaries from the raw data. It is
written for a judge or reviewer who wants to check the work rather than trust it.

## What the analysis promises

- **Split by person.** No person's drawings or recordings are ever in both the training and the test part
  of a fold. Every fold builder asserts this and stops if it is violated.
- **Fixed folds.** StratifiedGroupKFold(5), repeated 3 times with seeds 42, 43 and 44. Fold assignment
  depends on the scikit-learn version, so the environment pins scikit-learn 1.8.0.
- **Everything that learns is fit inside the training fold.** Scalers, imputers, classifiers,
  hyperparameters and, in Round 7, the choice of model itself.
- **Plans fixed before running.** Each round's rules are in `CLAUDE_CODE_PROMPT_ROUND6.md` and the Round 7
  plan. Choices the plans left open are written in the docstrings of `r6_common.py`, `r7h_common.py` and
  `voice_audit/scripts/r7_common.py`, before any result of that round existed. The one amendment made
  before any Round 7 feature existed (Praat CPPS fit method) is recorded there with its reason.
- **Nothing is overwritten.** Report scripts refuse to write over an existing result file.

## Folders

| Part | Folder | Results |
|---|---|---|
| Handwriting | `<DATA_ROOT>/handwriting` | `results_cv\round6_*`, `results_cv\round7_*` |
| Voice | `<DATA_ROOT>/neurotrace\voice_audit` | `results\round6_*`, `results\round7_*` |

Raw data:

- **Handwriting:** HandPD meander and spiral, the Zham spiral and wave sets, and NewHandPD, under `data\`
  (see `download_data.py` and `extract_zips.py`).
- **Voice:** under `voice_audit\data\`:
  - `archive12`: the Figshare synthetic vowels (10.6084/m9.figshare.7628819).
  - `archive11`: the /a/ recordings.
  - `kcl`: MDVR-KCL from Zenodo 10.5281/zenodo.2867216. Its zip MD5 is
    98c51bdd2b092b93f8bb038dea4505fa.

## Environment

1. Install Python 3.11.9.
2. Create the venv and install the pinned packages:
   ```
   python -m venv .venv-round6
   .venv-round6\Scripts\python -m pip install -r requirements-round7.txt
   ```
   `requirements-round7.txt` is `requirements-round6.txt` plus praat-parselmouth, opensmile and
   transformers. No Round 6 package changes version.
3. GPU: torch uses an NVIDIA GPU when one is available. It is needed only for speed: the Round 7 voice
   embeddings and the Round 7 EfficientNetV2-S / ConvNeXt-T features run the same way on CPU, only slower.
   TensorFlow has no GPU support on native Windows, so all Keras work (model A, EfficientNetV2-B0) runs on
   CPU in every round.

## Running

```
powershell -ExecutionPolicy Bypass -File run_all_round6.ps1
powershell -ExecutionPolicy Bypass -File run_all_round7.ps1
powershell -ExecutionPolicy Bypass -File run_all_round8.ps1
```

Round 8 adds:
- `r8h_run.py` / `r8h_report.py`: Zham spiral + wave per-person fusion and the nested decision threshold.
- `voice_audit/scripts/r8_voice.py`: one fixed voice model per task on recording-level wav2vec2 features.
- `paper_evidence.py`: ROC, calibration and decision curves, plus the master table, built from saved predictions.
- `paper_permutation.py`: label-permutation tests that rerun the whole pipeline on shuffled labels.

The rules for each part are in the docstrings of `r8h_common.py` and `r8_voice.py`, written before any Round 8
number existed.

Round 9 is the external test on the Italian Parkinson's Voice and Speech dataset (IEEE DataPort, CC BY 4.0):
- Run it with `powershell -ExecutionPolicy Bypass -File run_all_round9.ps1`.
- Unzip the dataset first into `voice_audit\data\italian_pvs`, using Python's zipfile (paths are checked).
- The rules are in the docstring of `voice_audit/scripts/r9_external.py`.
- The plan, what it does and what may follow, is in `ROUND9_PLAN.md`.
- Results: `voice_audit\results\round9_external_summary.txt` / `round9_external_metrics.json`.
- Round 9b (`r9b_check.py`) tests whether the frozen model uses speech or recording conditions. Its rules are
  hash-locked in `round9b_rules_hash.txt`. It needs statsmodels 0.15.0; install it with every existing package
  pinned: `pip install statsmodels -c <pip freeze output>`.

- **Resuming:** both scripts resume from checkpoints, so a crash loses at most the current step.
- **Checkpoint folders:**
  - Round 6: `results_cv\_round6_partial` and `voice_audit\checkpoints`.
  - Round 7: `results_cv\_round7_partial` and `voice_audit\checkpoints\round7`.
- **Recomputing from scratch:** delete a round's checkpoint folder. Also move its result files aside,
  because the report scripts refuse to overwrite them.
- **Run times on the development laptop (16 threads, RTX 5060 laptop GPU):**
  - Round 6 handwriting (Grad-CAM over every image): several hours.
  - Round 7 voice nested selection: several hours.

## Reproduction checks built into the code

- **Round 6 H3:** recomputes the Round 5 original and strokes-only results and aborts unless every field
  matches `results_cv\_round5_partial\analysis1.json` to 1e-9.
- **Round 6 V4 and Round 7:** compare the deployed voice models' predictions on fixed files.
  - Round 7 also checks that the fixed `app.py` gives features identical to the Round 6 cache.
- **Round 7 voice outer folds:** built on recordings with the Round 6 inputs, so the person folds are
  Round 6's folds. The summarizer asserts the person sets match.

## Known limits a reviewer should know

- **Voice data:** the four-class vowel data are synthesized replicas (Figshare), not patient recordings.
- **Small external set:** NewHandPD, after deduplication against HandPD, has 30 subjects and only 2 with
  Parkinson's, so every external AUC rests on 2 positives.
- **Strokes-only masks on white-paper scans:**
  - Round 6 found the Round 5 strokes-only mask fails on white-paper NewHandPD scans.
  - Round 7's ink mask v2 also failed its pre-stated QC there, so no strokes-only external result from a
    passing mask exists.
- **Selected-model results:** the Round 7 "selected model" result is the nested estimate. The candidate
  tables are labelled "not a selection-free estimate" and should not be quoted as results.
- **Rounds reused the same people:** Rounds 1–8 all used the same people and folds. Each round's rules were fixed
  before it ran, but later rounds were designed knowing earlier results. For example, Round 8's voice model was
  chosen after Round 7. The scores are therefore somewhat optimistic, and only an external dataset can say how
  far.
- **Class balance (HandPD):** 74 of the 92 people have Parkinson's, so guessing "Parkinson's" for everyone
  already scores 0.80. Specificity is 0.67 there; balanced accuracy is the fairer measure.
- **Zham fusion:** it assumes the same code in the spiral and wave folders is the same person. The files
  cannot confirm this.
