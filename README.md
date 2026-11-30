# NeuroTrace: screening for Parkinson's disease from handwriting and voice

**Authors:** Andrew Shih, Luis Cruz-Mondragon. **Contributor:** Jerrin Moore. **Mentor:** Dr. Veronica Santini.

## Summary

NeuroTrace tests whether machine-learning models can tell people with Parkinson's disease (PD) from healthy
controls using drawings (spirals, waves, meanders) and speech. Every result is measured at the level of the
person, with person-split cross-validation: no person's data are ever in both training and testing.

The rules of each round were written into the analysis script before it ran. Results that did not hold up are
reported too.

Results:
- **Handwriting:** AUC 0.87–0.93 (HandPD meander 0.926; Zham spiral + wave 0.913).
- **English reading speech (MDVR-KCL):** AUC 0.946, label-permutation p = 0.005.
- **Italian external voice test:** the frozen English model scored AUC 0.76. Pre-registered checks showed this
  partly reflects recording conditions, so it is reported as a limitation, not as evidence of transfer.
- **Confound checks:** the project's audits found and removed several recording-condition and duplicate-data
  confounds.

## Data sources (no data are redistributed in this repository)

| Dataset | Use | Source |
|---|---|---|
| HandPD (meander, spiral) | handwriting | Pereira et al.; https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/ (Kaggle mirror `anonymous6623/meander-handpd-zip`) |
| NewHandPD | handwriting (external check) | same site as HandPD |
| Zham spiral and wave drawings | handwriting | Zham et al. 2017; Kaggle `kmader/parkinsons-drawings` (mirror `anonymous6623/parkinsons-archive-3`) |
| Synthetic vowels (HC / PD / PSP / MSA) | voice | Figshare, doi:10.6084/m9.figshare.7628819 |
| Voice samples (sustained /a/) | voice | Figshare, doi:10.6084/m9.figshare.23849127 |
| MDVR-KCL (reading, dialogue) | voice | Zenodo, doi:10.5281/zenodo.2867216 |
| Italian Parkinson's Voice and Speech | voice (external test) | IEEE DataPort, doi:10.21227/aw6b-tg17 (CC BY 4.0) |

Download each dataset from its source. Use `handwriting/download_data.py` (needs a Kaggle API token) and
`handwriting/extract_zips.py`. Unzip archives with Python's zipfile, with path checks.

## Folder layout

```
voice/          voice_audit scripts, Rounds 6-10, and neurotrace_rerun.py (the Round 6 feature extractor)
handwriting/    handwriting scripts, Rounds 4-10, the common/ package, run_all_round*.ps1, requirements
results/        round*_summary.txt / round*_metrics.json / rules-hash files, Rounds 4-10, and the
                results_cv/paper evidence files (permutation tests, learning curves)
```

The scripts expect the original working layout. Set the environment variable `DATA_ROOT` to a folder holding:

```
DATA_ROOT/handwriting/   = this repo's handwriting/ scripts + data/ + results_cv/ + .venv-round6/
DATA_ROOT/neurotrace/    = neurotrace_rerun.py + voice_audit/{scripts (this repo's voice/), data, results, checkpoints}
```

Absolute personal paths in the original code were replaced by `DATA_ROOT` (see `PACKAGE_REPORT.json`). Two
pre-registered scripts are copied byte-for-byte so that their SHA-256 still matches the hash recorded before they
ran: `voice/r9b_check.py` and `voice/r10_normalized.py`. Neither contains a personal path.

## Environment

Python 3.11.9. Install with:

```
python -m venv .venv-round6
.venv-round6\Scripts\python -m pip install -r handwriting/requirements-round7.txt
pip install statsmodels==0.15.0
```

Other notes:
- **scikit-learn 1.8.0 is pinned:** fold assignment depends on its version.
- **statsmodels:** needed only by Round 9b.
- **GPU:** speeds up the wav2vec2 and CNN feature extraction. It is never required.

## Paper tables and figures: where each comes from

| Paper item | Script | Result file |
|---|---|---|
| Handwriting main table (HandPD, Zham) | `handwriting/r7h_run.py`, `r8h_run.py`, `r8h_report.py` | `results/handwriting/round7_handwriting_*`, `round8_handwriting_*` |
| Voice main table (KCL, Figshare) | `voice/r8_voice.py` | `results/voice/round8_voice_*` |
| ROC, calibration and decision curves; master table (fig p1-p4) | `handwriting/paper_evidence.py` | `results/handwriting_paper/paper_evidence_summary.txt` |
| Permutation nulls, ROC bands, confusion matrices, Grad-CAM (fig p5-p8) | `handwriting/paper_figures2.py`, `paper_permutation.py`, `voice/paper_permutation_voice.py` | `results/handwriting_paper/permutation_*.json` |
| 1000-permutation tests, learning curves (Round 10a) | `handwriting/paper_round10_hw.py`, `voice/paper_round10_voice.py` | `results/handwriting_paper/permutation1000_*.json`, `learning_curve_*.json` |
| Round 6 confound audit (conditions-only models, duplicates, leaky vs grouped CV) | `voice/v0_extract.py` ... `v9_figures.py`; `handwriting/r6_*.py` | `results/voice/round6_voice_*`, `results/handwriting/round6_handwriting_*` |
| External Italian test (E1-E4) and silence diagnostic | `voice/r9_external.py`, `r9_diag_silence.py`, `r9_figure.py` | `results/voice/round9_external_*`, `round9_silence_diagnostic.txt` |
| Speech vs recording conditions (Round 9b) | `voice/r9b_check.py` | `results/voice/round9b_check_*`, `round9b_rules_hash.txt` |
| Acquisition-normalized voice test (Round 10 Part A) | `voice/r10_normalized.py` | `results/voice/round10_normalized_*`, `round10_rules_hash.txt` |
| Condition-robust voice model (Round 10b) | `voice/r10b_robust.py` | `results/voice/round10b_robust_*` |

## Rerunning each round

Run these from `DATA_ROOT/handwriting` in PowerShell:

```
powershell -ExecutionPolicy Bypass -File run_all_round6.ps1
powershell -ExecutionPolicy Bypass -File run_all_round7.ps1
powershell -ExecutionPolicy Bypass -File run_all_round8.ps1
powershell -ExecutionPolicy Bypass -File run_all_round9.ps1
powershell -ExecutionPolicy Bypass -File run_all_round10.ps1 -Part all
```

Rounds 4 and 5: run `python round4.py`, `python round4_report.py`, `python round5.py` and
`python round5_report.py` from the handwriting folder. `handwriting/REPRODUCE.md` gives run times, checkpoint
folders and the reproduction checks built into the code.

## Pre-registration practice

- **Rules written first:** each round's rules are in the module docstring of its main script, dated, and written
  before any result of that round existed.
- **Amendments:** any change needed before running is listed as an amendment, with its reason.
- **Hash locks:** for Rounds 9b and 10, the SHA-256 of the script was written to a `*_rules_hash.txt` file before
  anything was computed. A script stops if it was edited after hashing.
- **Reproduction gates:**
  - Each round first reproduces an earlier saved result exactly. For example, Round 10 reruns the Round 6
    four-class SVM and requires 51/83 and AUC 0.802 before running.
  - Each permutation test requires its observed AUC to match the saved value.
- **No overwriting:** report scripts refuse to overwrite earlier result files.

## Known limits

- **Rounds 1–8 reused the same people.** Later rounds were designed knowing earlier results, so the
  within-cohort scores are somewhat optimistic.
- **External handwriting check:** the NewHandPD external set has only 2 patients after deduplication.
- **Italian voice test:** this cohort is confounded by recording sessions (silence alone gives AUC 0.99
  inside it).
- **No combined diagnosis:** no dataset has handwriting and voice from the same people, so no combined
  handwriting + voice result is claimed.

## License

MIT; see `LICENSE`.
