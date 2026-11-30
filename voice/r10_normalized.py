r"""
NeuroTrace Round 10 PART A: acquisition-normalized voice test. Rules frozen 2026-11-30 (afternoon, before any
Round 10 PART A number existed). The SHA-256 of this file is written to results/round10_rules_hash.txt before
anything is computed. The full user prompt follows verbatim, then the Amendments (all made BEFORE the first result).

=================================== USER PROMPT (verbatim) ===================================
# NeuroTrace Round 10: acquisition-normalized voice test + reproducibility package

Two parts. Part A is a locked, pre-registered experiment. Part B is packaging. Do Part A first.

General rules: the rules below were written on 2026-11-30 before any Round 10 number existed. Do not change a
rule after seeing a result. Report every number, good or bad. Overwrite nothing from earlier rounds. If a rule
cannot be followed exactly, stop and report why rather than improvising. Any change you must make before running
goes in an "Amendments" list in the docstring, with the reason, BEFORE the first result is computed.

## PART A. Does the voice signal survive removal of recording-condition differences?

Why: in Round 6, a model given only duration, loudness, peak amplitude, sample rate and noise floor predicted the
four-class labels with AUC 0.781. This test removes those differences from the audio itself and asks whether the
diagnosis signal remains.

### A0. Freeze the rules
Create `voice_audit/scripts/r10_normalized.py` with this whole prompt in its module docstring, date and time.
Write its SHA-256 to `voice_audit/results/round10_rules_hash.txt` before computing anything. Outputs:
`voice_audit/checkpoints/round10/`, `voice_audit/results/round10_normalized_summary.txt`,
`round10_normalized_metrics.json`, `fig_r10_normalized.png` (600 dpi).

### A1. Reproduction gate
Rerun the Round 6 primary four-class SVM (same file set after V2 deduplication, same 33 features, same
StratifiedGroupKFold(5) x 3 seeds 42-44, same nested grid, same person aggregation). It must reproduce 51/83
persons correct and macro AUC 0.802 (to 1e-3). If not, STOP and report the difference.

### A2. Tasks (same persons, recordings and folds as Round 6)
- PRIMARY: four-class vowels (HC / PD / PSP / MSA, 83 persons, 423 recordings).
- Secondary: vowels PD vs HC (44), AHH PD vs HC (81), read text + dialogue PD vs HC (37).

### A3. Acquisition normalization (applied to every recording, all classes alike)
Variant N (normalized):
1. `librosa.load(sr=None, mono=True)`; resample to 16 kHz (all tasks).
2. Trim leading and trailing silence: `librosa.effects.trim(y, top_db=30)`.
3. Fixed length: take the centered segment of exactly L seconds, L = 2.0 s for the three sustained-vowel tasks and
   L = 20.0 s for text/dialogue. Recordings shorter than L after trimming are DROPPED; report the number dropped
   per class and any person left with no recording (that person is excluded from Variant N, and the Round 6
   model is re-scored on the same reduced person set for a fair comparison, reported alongside).
4. Loudness: scale so segment RMS = -20 dBFS.

Variant N2 (normalized + noise-floor matched): Variant N, then add white Gaussian noise at a fixed SNR of 30 dB
relative to the segment RMS (numpy default_rng(2026), seeded per recording by its sorted index). This equalizes
the noise floor across groups.

PRIMARY variant = N2. Variant N is secondary.

### A4. Features and model (no other change)
Same Round 6 extractor (`neurotrace_rerun.py extract_features_for_file` logic, applied to the in-memory segment)
EXCEPT drop the two features that normalization makes constant (duration and RMS mean): 31 features. Same RBF SVM,
same nested grid, same folds and seeds, same person aggregation (mean probability per person, mean over repeats).
Also refit logistic regression (C = 1) as in Round 6.

### A5. Conditions-only control on the normalized audio
Recompute the Round 6 conditions-only feature set (duration, RMS loudness, peak amplitude, sample rate, noise
floor; same definitions as Round 6 V6) on the N2 segments and run the Round 6 conditions-only SVM with the same
folds. Report its person-level AUC. This shows whether the normalization actually removed the confound.

### A6. Metrics (person level unless stated)
Accuracy with Clopper-Pearson 95% CI; one-sided exact binomial p vs chance (0.25 four-class, 0.5 binary); balanced
accuracy; per-class recall; confusion matrix; AUC (macro one-vs-rest for four-class) with 2000-sample person
bootstrap 95% CI (default_rng(2026)); exact McNemar vs the Round 6 model on the same persons. Also recording-level
accuracy and AUC.

### A7. Pre-stated verdict for the PRIMARY (four-class, N2). Print exactly one line:
- "signal survives normalization": N2 conditions-only AUC < 0.65 AND N2 SVM macro AUC >= 0.75 AND its 95% CI
  lower bound > 0.5.
- "signal partly survives": N2 conditions-only AUC < 0.65 AND N2 SVM macro AUC CI lower bound > 0.5, but point
  AUC < 0.75.
- "signal does not survive": N2 SVM macro AUC CI includes 0.5.
- "normalization incomplete": N2 conditions-only AUC >= 0.65 (then also report the SVM result, no further claim).
Print the same verdict line for each secondary task (applied with 0.5 chance for binary tasks).

### A8. Figure
`fig_r10_normalized.png`: grouped bars of person-level AUC with CIs for each task: Round 6 original, N, N2,
N2 conditions-only. Dashed line at 0.5. Matplotlib default style, DejaVu Sans, 600 dpi.

## PART B. Reproducibility package (no new analysis)
(Part B is packaging only and is done outside this script.)
=================================== END OF USER PROMPT ===================================

AMENDMENTS (made before any Part A result; each with its reason)
 M1 ReadText 33 s skip. The Round 6 extractor drops the first 33 s of every KCL ReadText file (spoken instructions)
    before computing features. A3 does not mention it. To keep "same recordings" (A2) and "same extractor logic"
    (A4), the 33 s are dropped right after loading, before resampling and trimming. SpontaneousDialogue: no skip.
 M2 In-memory extractor. extract_features_for_file takes a path, so its body is reproduced line by line as
    feats_from_signal(y, sr) (same calls, same parameters, same try/except fallbacks). Gate G0 before A1: on the
    first 3 sorted vowel files, the first AHH file and the first ReadText file that HAVE Round 6 features (files
    the extractor rejected as < 1 s, e.g. the *_LF glottal-pulse files, are skipped because Round 6 never used
    them; found in a smoke test of the gate before any result), feats_from_signal applied to the
    natively loaded (and, for ReadText, 33 s-skipped) signal must equal the stored Round 6 v4 features
    (np.allclose rtol 1e-6, atol 1e-8); otherwise STOP.
 M3 Feature order. The 31 features are the Round 6 33 minus "duration" and "rms_mean"; rms_std is kept (it is not
    constant after normalization). The six Round 6 conditions columns are used for A5 exactly as V6 defined them
    (duration, rms_mean, rms_std, peak_amplitude, sample_rate, noise_floor = 10th percentile of frame RMS);
    the prompt's "five" lists them grouped. Constant columns stay in (StandardScaler leaves them at 0).
 M4 Noise seeding. "default_rng(2026), seeded per recording by its sorted index" is implemented as
    np.random.default_rng([2026, i]) where i is the recording's index in the sorted list of ALL audio paths used by
    any of the four tasks, so a file shared by two tasks gets identical noise. Noise std = segment RMS x 10^(-30/20).
    No clipping is applied (signals stay float); -20 dBFS RMS means RMS = 0.1 of full scale 1.0.
 M5 Centered segment: start = (len - L*16000) // 2, exact L*16000 samples.
 M6 Same folds when recordings are dropped. Round 6 folds come from StratifiedGroupKFold on the full Round 6 table.
    For each seed the PERSON -> fold map of the full table is computed once and reused on the reduced table, so a
    person is always in the same outer fold as in Round 6. If nothing is dropped this is identical to Round 6.
 M7 Round 6 comparison on the reduced person set: the saved Round 6 out-of-fold recording probabilities
    (checkpoints/cv_<task>_svm.json, mean over 3 repeats) are averaged per person and restricted to the persons kept
    in Variant N2 (re-scored, not refit), as A3 says. McNemar uses these persons.
 M8 Bootstrap: A6 asks for default_rng(2026); the Round 6 metric helper used seed 42. For Round 10 the 2000-draw
    person bootstrap uses default_rng(2026) (the helper's seed is set to 2026 for this script only). The Round 6
    numbers quoted for comparison are recomputed with the same 2026 bootstrap so CIs are comparable.
 M9 Text task = the Round 6 "text_pd_vs_hc" task, which pools ReadText and SpontaneousDialogue recordings (73
    recordings, 37 persons), as in Round 6.
 M10 The checkpoints of this script go in checkpoints/round10/normalized/ (checkpoints/round10/ already holds the
    Round 10b robust-model caches, which use different file names).
USAGE  python r10_normalized.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_metrics as CM  # noqa: E402
from common import (CKPT, N_OUTER, RESULTS, SEEDS, FEATURE_NAMES, json_default,  # noqa: E402
                    list_recordings, load_ckpt)

CM.BOOT_SEED = 2026                                     # M8
OUTDIR = CKPT / "round10" / "normalized"
OUTDIR.mkdir(parents=True, exist_ok=True)
HASH = RESULTS / "round10_rules_hash.txt"
SUMMARY = RESULTS / "round10_normalized_summary.txt"
METRICS = RESULTS / "round10_normalized_metrics.json"
FIG = RESULTS / "fig_r10_normalized.png"
SR = 16000
L_S = {"fourclass_vowels": 2.0, "vowels_pd_vs_hc": 2.0, "ahh_pd_vs_hc": 2.0, "text_pd_vs_hc": 20.0}
TARGET_RMS = 10 ** (-20 / 20)
SNR_DB = 30.0
ORDER = ["fourclass_vowels", "vowels_pd_vs_hc", "ahh_pd_vs_hc", "text_pd_vs_hc"]
KEEP31 = [i for i, n in enumerate(FEATURE_NAMES) if n not in ("duration", "rms_mean")]


# ------------------------------------------------------------------ A0 hash ---
def freeze() -> str:
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if HASH.exists():
        old = HASH.read_text(encoding="utf-8").split()[0]
        if old != h:
            raise SystemExit(f"STOP: rules file changed since hashing ({old} != {h})")
    else:
        HASH.write_text(f"{h}  r10_normalized.py  written {datetime.now():%Y-%m-%d %H:%M:%S}\n", encoding="utf-8")
    return h


# ------------------------------------------------------------------ extractor (M2) ---
def feats_from_signal(y, sr):
    import librosa
    feats = [len(y) / float(sr)]
    try:
        rms = librosa.feature.rms(y=y)[0]; feats += [rms.mean(), rms.std()]
    except Exception:
        feats += [0.0, 0.0]
    try:
        z = librosa.feature.zero_crossing_rate(y)[0]; feats += [z.mean(), z.std()]
    except Exception:
        feats += [0.0, 0.0]
    try:
        f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr); feats += [np.nanmean(f0), np.nanstd(f0)]
    except Exception:
        feats += [0.0, 0.0]
    try:
        m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13); feats += m.mean(axis=1).tolist() + m.std(axis=1).tolist()
    except Exception:
        feats += [0.0] * 26
    return [float(v) for v in feats]


def conditions_from_signal(y, sr):
    import librosa
    rms = librosa.feature.rms(y=y)[0]
    return [len(y) / float(sr), float(rms.mean()), float(rms.std()), float(np.max(np.abs(y))), float(sr),
            float(np.percentile(rms, 10))]


def load_native(path):
    import librosa
    y, sr = librosa.load(path, sr=None, mono=True)
    if "ReadText" in path.replace("\\", "/"):                  # M1
        y = y[min(len(y), int(33.0 * sr)):]
    return y, sr


def gate_extractor():
    v4 = load_ckpt("v4_features")["rows"]
    rows = [r for r in list_recordings() if v4.get(r["path"], {}).get("features") is not None]
    pick = ([r for r in rows if r["source"] == "vowels"][:3] + [r for r in rows if r["source"] == "ahh"][:1]
            + [r for r in rows if r["dataset"] == "kcl_ReadText"][:1])
    out = []
    for r in pick:
        y, sr = load_native(r["path"])
        mine, stored = np.asarray(feats_from_signal(y, sr)), np.asarray(v4[r["path"]]["features"], float)
        diff = float(np.max(np.abs(mine - stored)))
        if not np.allclose(mine, stored, rtol=1e-6, atol=1e-8):
            raise SystemExit(f"STOP (G0): in-memory extractor differs from Round 6 on {r['path']} (max diff {diff})")
        out.append({"file": Path(r["path"]).name, "max_abs_diff": diff})
    return out


# ------------------------------------------------------------------ A3 normalization ---
def segment(path, L):
    import librosa
    y, sr = load_native(path)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y, _ = librosa.effects.trim(y, top_db=30)
    n = int(round(L * SR))
    if len(y) < n:
        return None
    s = (len(y) - n) // 2                                     # M5
    seg = y[s:s + n].astype(np.float64)
    rms = float(np.sqrt(np.mean(seg ** 2)))
    if rms <= 0:
        return None
    return seg * (TARGET_RMS / rms)


def add_noise(seg, idx):
    rms = float(np.sqrt(np.mean(seg ** 2)))
    rng = np.random.default_rng([2026, idx])                 # M4
    return seg + rng.normal(0.0, rms * 10 ** (-SNR_DB / 20), len(seg))


def _work(i, p, L):
    warnings.filterwarnings("ignore")
    seg = segment(p, L)
    if seg is None:
        return f"{p}|{L}", None
    n2 = add_noise(seg, i)
    return f"{p}|{L}", {"N": feats_from_signal(seg.astype(np.float32), SR),
                        "N2": feats_from_signal(n2.astype(np.float32), SR),
                        "N2_cond": conditions_from_signal(n2.astype(np.float32), SR)}


def extract_all(all_paths):
    ck = OUTDIR / "features.json"
    done = json.loads(ck.read_text(encoding="utf-8")) if ck.exists() else {}
    from joblib import Parallel, delayed
    todo = [(i, p, L) for (p, L), i in all_paths.items() if f"{p}|{L}" not in done]
    for s in range(0, len(todo), 64):
        res = Parallel(n_jobs=6)(delayed(_work)(i, p, L) for i, p, L in todo[s:s + 64])
        for key, val in res:
            done[key] = val
        ck.write_text(json.dumps(done), encoding="utf-8")
        print(f"  features {len(done)}/{len(all_paths)} {datetime.now():%H:%M}", flush=True)
    return done


# ------------------------------------------------------------------ CV with fixed person folds (M6) ---
def person_folds(t):
    from sklearn.model_selection import StratifiedGroupKFold
    maps = []
    for seed in SEEDS:
        m = {}
        skf = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        for k, (_tr, te) in enumerate(skf.split(t["X"], t["y"], t["groups"])):
            for g in set(t["groups"][te]):
                m[g] = k
        maps.append(m)
    return maps


def cv_fixed(X, y, g, classes, kind, maps):
    per_repeat = []
    for m in maps:
        oof = np.full((len(y), len(classes)), np.nan)
        fold = np.array([m[s] for s in g])
        for k in range(N_OUTER):
            te, tr = fold == k, fold != k
            if not te.any():
                continue
            assert not set(g[tr]) & set(g[te]), "person in both train and test"
            model, _bp = CM.fit_model(kind, X[tr], y[tr], g[tr])
            oof[te] = CM.aligned_proba(model, X[te], classes)
        assert not np.isnan(oof).any()
        per_repeat.append(oof)
    return np.mean(per_repeat, axis=0)


def evaluate(y, P, g, classes):
    subs, ys, ps = CM.subject_level(y, P, g)
    subj = CM.metrics(ys, ps, subs, classes)
    k = int(subj["correct"].split("/")[0])
    chance = 0.25 if len(classes) == 4 else 0.5
    from scipy.stats import binomtest
    subj["binomial_p_one_sided_vs_chance"] = float(binomtest(k, len(ys), chance, alternative="greater").pvalue)
    if len(classes) == 2:
        from sklearn.metrics import balanced_accuracy_score
        pred = np.where(ps[:, 1] >= 0.5, classes[1], classes[0])
        subj["balanced_accuracy"] = float(balanced_accuracy_score(ys, pred))
        subj["per_class_recall"] = {"HC": subj["specificity"], "PD": subj["sensitivity"]}
    rec = CM.metrics(y, P, g, classes)
    return {"person": subj, "recording": {k2: rec[k2] for k2 in ("accuracy", "correct", "auc", "auc_ci")}}, subs


def round6_reduced(task, keep_persons, classes):
    r6 = load_ckpt(f"cv_{task}_svm")
    y, g, P = np.asarray(r6["labels"]), np.asarray(r6["groups"]), np.asarray(r6["proba_mean"])
    m = np.isin(g, list(keep_persons))
    ev, _ = evaluate(y[m], P[m], g[m], classes)
    full, _ = evaluate(y, P, g, classes)
    return ev, full


def verdict(cond_auc, ci, auc, chance=0.5):
    if cond_auc >= 0.65:
        return "normalization incomplete"
    if ci[0] <= chance:
        return "signal does not survive"
    return "signal survives normalization" if auc >= 0.75 else "signal partly survives"


# ------------------------------------------------------------------ task ---
def run_task(task, feats, maps_full, t_full):
    classes, L = t_full["classes"], L_S[task]
    keep = [i for i, p in enumerate(t_full["paths"]) if feats[f"{p}|{L}"] is not None]
    dropped = [i for i in range(len(t_full["paths"])) if i not in keep]
    y, g = t_full["y"][keep], t_full["groups"][keep]
    persons_lost = sorted(set(t_full["groups"]) - set(g))
    rep = {"recordings_total": len(t_full["paths"]), "recordings_kept": len(keep),
           "dropped_per_class": {c: int(sum(t_full["y"][i] == c for i in dropped)) for c in classes},
           "persons_excluded": persons_lost}
    X = {v: np.asarray([feats[f"{t_full['paths'][i]}|{L}"][v] for i in keep], float) for v in ("N", "N2")}
    Xc = np.asarray([feats[f"{t_full['paths'][i]}|{L}"]["N2_cond"] for i in keep], float)
    out, corr = {}, {}
    for name, Xm, kind in (("N_svm", X["N"][:, KEEP31], "svm"), ("N2_svm", X["N2"][:, KEEP31], "svm"),
                           ("N_logreg", X["N"][:, KEEP31], "logreg"), ("N2_logreg", X["N2"][:, KEEP31], "logreg"),
                           ("N2_conditions_only_svm", Xc, "svm")):
        P = cv_fixed(Xm, y, g, classes, kind, maps_full)
        out[name], subs = evaluate(y, P, g, classes)
        corr[name] = (subs, out[name]["person"]["_correct_vector"])
        print(f"  {task} {name}: person AUC {out[name]['person']['auc']:.3f} acc {out[name]['person']['correct']}",
              flush=True)
    r6_red, r6_full = round6_reduced(task, set(g), classes)
    out["round6_svm_same_persons"], out["round6_svm_all_persons"] = r6_red, r6_full
    s6 = load_ckpt(f"cv_{task}_svm")
    s6subs, _ys, _ps = CM.subject_level(np.asarray(s6["labels"]), np.asarray(s6["proba_mean"]),
                                        np.asarray(s6["groups"]))
    for name in ("N_svm", "N2_svm"):
        subs, cv = corr[name]
        red_subs = [s for s in s6subs if s in set(subs)]
        r6c = dict(zip(red_subs, r6_red["person"]["_correct_vector"]))
        out[name]["mcnemar_vs_round6_same_persons"] = CM.mcnemar_exact([r6c[s] for s in subs], cv)
    p = out["N2_svm"]["person"]
    out["verdict"] = verdict(out["N2_conditions_only_svm"]["person"]["auc"], p["auc_ci"], p["auc"], 0.5)
    out["chance_for_binomial"] = 0.25 if len(classes) == 4 else 0.5
    rep.update(out)
    return rep


# ------------------------------------------------------------------ report ---
def line(lbl, m):
    p = m["person"]
    ci, aci = p["accuracy_ci_clopper_pearson"], p["auc_ci"]
    return (f"    {lbl:28s} persons acc {p['accuracy']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] ({p['correct']}), "
            f"binom p {p['binomial_p_one_sided_vs_chance']:.4g}, bal acc {p['balanced_accuracy']:.3f}, "
            f"AUC {p['auc']:.3f} [{aci[0]:.3f}, {aci[1]:.3f}] | recordings acc {m['recording']['accuracy']:.3f}, "
            f"AUC {m['recording']['auc']:.3f}")


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    arms = [("round6_svm_same_persons", "Round 6 original"), ("N_svm", "N"), ("N2_svm", "N2"),
            ("N2_conditions_only_svm", "N2 conditions-only")]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.2
    for j, (k, lab) in enumerate(arms):
        aucs = [res[t][k]["person"]["auc"] for t in ORDER]
        lo = [a - res[t][k]["person"]["auc_ci"][0] for a, t in zip(aucs, ORDER)]
        hi = [res[t][k]["person"]["auc_ci"][1] - a for a, t in zip(aucs, ORDER)]
        ax.bar(np.arange(len(ORDER)) + (j - 1.5) * w, aucs, w, yerr=[lo, hi], capsize=3, label=lab)
    ax.axhline(0.5, ls="--", color="k", lw=1)
    ax.set_xticks(np.arange(len(ORDER)))
    ax.set_xticklabels(["Four-class vowels\n(primary)", "Vowels PD vs HC", "AHH PD vs HC", "Text + dialogue\nPD vs HC"])
    ax.set_ylabel("Person-level AUC (95% CI)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Round 10: does the voice signal survive acquisition normalization?")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG, dpi=600)


def main():
    warnings.filterwarnings("ignore")
    for f in (SUMMARY, METRICS, FIG):
        if f.exists():
            raise SystemExit(f"refusing to overwrite {f}")
    h = freeze()
    g0 = gate_extractor()
    print("G0 in-memory extractor matches Round 6:", g0, flush=True)
    t4 = CM.task_table("fourclass_vowels")
    cv = CM.grouped_cv(t4, "svm")
    ev = CM.evaluate_cv(t4, cv)["subject_level"]
    if ev["correct"] != "51/83" or abs(ev["auc"] - 0.802) > 1e-3:
        raise SystemExit(f"STOP (A1): Round 6 rerun gives {ev['correct']}, AUC {ev['auc']:.4f} (need 51/83, 0.802)")
    a1 = {"correct": ev["correct"], "auc": ev["auc"]}
    print(f"A1 reproduction gate passed: {a1}", flush=True)
    tables = {t: CM.task_table(t) for t in ORDER}
    paths = sorted({p for t in ORDER for p in tables[t]["paths"]})
    all_paths = {(p, L_S[t]): paths.index(p) for t in ORDER for p in tables[t]["paths"]}
    feats = extract_all(all_paths)
    res = {t: run_task(t, feats, person_folds(tables[t]), tables[t]) for t in ORDER}
    lines = [f"NeuroTrace Round 10 PART A: acquisition-normalized voice test (rules sha256 {h})",
             f"G0 extractor check: max diff {max(x['max_abs_diff'] for x in g0):.2e} on {len(g0)} files",
             f"A1 reproduction gate: Round 6 four-class SVM {a1['correct']}, macro AUC {a1['auc']:.4f} -> PASSED", ""]
    for t in ORDER:
        r = res[t]
        lines += [f"[{t}]{'  PRIMARY' if t == 'fourclass_vowels' else ''}  L = {L_S[t]} s",
                  f"  recordings kept {r['recordings_kept']}/{r['recordings_total']}; dropped per class "
                  f"{r['dropped_per_class']}; persons excluded {r['persons_excluded'] or 'none'}",
                  line("Round 6 SVM (same persons)", r["round6_svm_same_persons"]),
                  line("Round 6 SVM (all persons)", r["round6_svm_all_persons"])]
        for k in ("N_svm", "N2_svm", "N_logreg", "N2_logreg", "N2_conditions_only_svm"):
            lines.append(line(k, r[k]))
        for k in ("N_svm", "N2_svm"):
            mc = r[k]["mcnemar_vs_round6_same_persons"]
            lines.append(f"    McNemar {k} vs Round 6 (same persons): Round6-only {mc['reference_only_correct']}, "
                         f"{k}-only {mc['other_only_correct']}, exact p = {mc['p_exact_two_sided']:.4f}")
        pc = r["N2_svm"]["person"]
        lines += [f"    N2 SVM per-class recall {pc['per_class_recall']}",
                  f"    N2 SVM confusion (rows true, cols pred, order {pc['class_order']}): "
                  f"{pc['confusion_rows_true_cols_pred']}",
                  f"  VERDICT: {r['verdict']}", ""]
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    METRICS.write_text(json.dumps({"rules_sha256": h, "G0": g0, "A1": a1, "tasks": CM.strip_private(res)},
                                  indent=1, default=json_default), encoding="utf-8")
    figure(res)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
