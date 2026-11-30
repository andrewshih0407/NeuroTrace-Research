"""
NeuroTrace Round 8, PART V8 (voice): pre-registered rules + runner. Written 2026-11-30, before any Round 8 voice
number existed. Nothing below is changed after seeing results; every result is reported, including worse ones.
No earlier result file is overwritten (checkpoints in checkpoints/round8; outputs results/round8_voice_*).

Why Round 8: in Round 7, choosing among 11 window-level model families per outer fold was unstable on 37-83
persons and lost to the Round 6 single model on three of four tasks. Round 8 therefore (a) fixes ONE primary
model per task in advance (no selection among families) and (b) moves from 1 s windows to one vector per
RECORDING (mean of that recording's window feature vectors), so each training row is a whole recording.

Honest disclosure: the primary family below was chosen after Round 7, whose inner selection picked
wav2vec2-base middle-layer LR most often (ahh 8/15, text 6/15 outer folds). Round 7 also saw these outer test
folds. The primary is therefore not independent of earlier rounds on the same data; the paper must say so.
Only an external dataset can remove that dependence.

Data and folds: Round 7 window features (checkpoints/round7/features; 1 s windows after 30 dB trim, ReadText
first 33 s dropped). Outer folds = StratifiedGroupKFold(5) x 3, seeds 42-44, on recordings exactly as Rounds
6-7, so the person folds are identical. Recordings without a full window are absent, as in Round 7.

PRIMARY V8 (every task): recording vector = mean of the recording's wav2vec2-base layer-6 window embeddings
(768); StandardScaler + LogisticRegression (lbfgs, max_iter 5000); C from {0.001, 0.01, 0.1, 1} chosen by
inner GroupKFold(3) by person on the outer training recordings (person-level balanced accuracy of mean
recording probabilities; ties go to the smaller C). Person score = mean of the person's recording
probabilities; repeats averaged; PD if >= 0.5 (argmax for four-class).

SECONDARY (each reported; labelled "not a selection-free estimate"):
  S1 recording-mean eGeMAPSv02 (V-C) + median imputer + scaler + LR, same inner C grid.
  S2 recording-mean V-E (Praat clinical + eGeMAPS; vowel tasks add the dataset-2 columns) + LR, same grid.
  S3 mean log-odds of PRIMARY and S1 (pre-stated simple ensemble; for four-class, mean of log-probabilities).
Fusion (secondary, as Round 7): KCL ReadText + SpontaneousDialogue, mean person log-odds of the PRIMARY.

Metrics: cv_metrics.metrics (person level; accuracy + Clopper-Pearson CI, sensitivity, specificity, AUC with
person bootstrap CI; macro OvR AUC for four-class). Exact McNemar against the Round 7 selected model and the
Round 6 unsegmented V-A SVM on the same persons.
USAGE  python r8_voice.py
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CKPT, RESULTS, SEEDS  # noqa: E402
from cv_metrics import mcnemar_exact, metrics, strip_private  # noqa: E402
from r7_common import json_default  # noqa: E402
from r7_select import load_task, outer_folds  # noqa: E402
from r7_summarize import correct_vec, person_oof, round6_svm_persons  # noqa: E402

R8_CKPT = CKPT / "round8"
R8_CKPT.mkdir(parents=True, exist_ok=True)
SUMMARY = RESULTS / "round8_voice_summary.txt"
METRICS = RESULTS / "round8_voice_metrics.json"
TASKS = ("fourclass_vowels", "ahh_pd_vs_hc", "vowels_pd_vs_hc", "text_pd_vs_hc", "dialogue_pd_vs_hc")
C_GRID = (0.001, 0.01, 0.1, 1)
ARMS = {"PRIMARY_w2v_mid_lr": "w2v_mid", "S1_egemaps_lr": "VC", "S2_VE_lr": "VE"}
N_INNER = 3


def rec_matrix(d: dict, fset: str) -> tuple[np.ndarray, np.ndarray]:
    """One row per recording that has windows: mean of its window vectors (NaN-aware for hand features)."""
    recs = np.unique(d["rec_of_win"])
    X = d["X"][fset]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = np.vstack([np.nanmean(X[d["rec_of_win"] == r], axis=0) for r in recs])
    return recs, M


def make(fset: str, C: float):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    steps = [] if fset.startswith("w2v") else [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
    return Pipeline(steps + [("sc", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=5000))])


def fit_proba(fset, C, Xtr, ytr, Xte, classes):
    m = make(fset, C).fit(Xtr, ytr)
    out = np.zeros((len(Xte), len(classes)))
    p = m.predict_proba(Xte)
    for j, c in enumerate(m.classes_):
        out[:, list(classes).index(c)] = p[:, j]
    return out


def person_mean(P, y, g):
    subs = np.unique(g)
    return subs, np.array([y[g == s][0] for s in subs]), np.vstack([P[g == s].mean(axis=0) for s in subs])


def bal_acc(ys, ps, classes):
    from sklearn.metrics import balanced_accuracy_score
    pred = (np.where(ps[:, 1] >= 0.5, classes[1], classes[0]) if len(classes) == 2
            else np.asarray(classes)[ps.argmax(axis=1)])
    return float(balanced_accuracy_score(ys, pred))


def inner_C(fset, X, y, g, classes):
    from sklearn.model_selection import GroupKFold
    folds = list(GroupKFold(n_splits=N_INNER).split(X, y, g))
    scores = []
    for C in C_GRID:
        oof = np.zeros((len(y), len(classes)))
        for a, b in folds:
            assert not set(g[a]) & set(g[b]), "inner person leak"
            oof[b] = fit_proba(fset, C, X[a], y[a], X[b], classes)
        _s, ys, ps = person_mean(oof, y, g)
        scores.append(bal_acc(ys, ps, classes))
    return C_GRID[int(np.argmax(scores))], scores       # first max = smaller C


def run_task(task: str) -> dict:
    ck = R8_CKPT / f"v8_{task}.json"
    if ck.exists():
        return json.loads(ck.read_text(encoding="utf-8"))
    d = load_task(task)
    classes = d["classes"]
    mats = {arm: rec_matrix(d, fs) for arm, fs in ARMS.items()}
    recs = mats["PRIMARY_w2v_mid_lr"][0]
    yr, gr = d["labels"][recs], d["groups"][recs]
    persons = np.unique(gr)
    out = {"n_recordings": int(len(recs)), "n_persons": int(len(persons))}
    reps = {arm: [] for arm in ARMS}
    chosen = {arm: [] for arm in ARMS}
    for seed in SEEDS:
        P = {arm: np.full((len(recs), len(classes)), np.nan) for arm in ARMS}
        for k, (_trw, _tew, te_rec) in enumerate(outer_folds(d, seed)):
            te = np.isin(recs, te_rec)
            tr = ~te
            assert not set(gr[tr]) & set(gr[te]), "outer person leak"
            for arm, fs in ARMS.items():
                X = mats[arm][1]
                C, sc = inner_C(fs, X[tr], yr[tr], gr[tr], classes)
                chosen[arm].append({"seed": seed, "fold": k, "C": C, "inner_bal_acc": sc})
                P[arm][te] = fit_proba(fs, C, X[tr], yr[tr], X[te], classes)
        for arm in ARMS:
            assert not np.isnan(P[arm]).any()
            _s, _y, pp = person_mean(P[arm], yr, gr)
            reps[arm].append(pp.tolist())
    out["persons"] = persons.tolist()
    out["person_labels"] = [str(yr[gr == s][0]) for s in persons]
    out["classes"] = [str(c) for c in classes]
    out["reps"] = reps
    out["chosen_C"] = chosen
    ck.write_text(json.dumps(out, default=json_default), encoding="utf-8")
    return out


def logp(p):
    return np.log(np.clip(p, 1e-7, 1 - 1e-7))


def ensemble(pa, pb):
    """Mean log-odds (binary) / mean log-probabilities renormalised (multi-class)."""
    z = (logp(pa) + logp(pb)) / 2
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def evaluate(task: str, r: dict) -> dict:
    classes = np.asarray(r["classes"])
    subs = np.asarray(r["persons"])
    ys = np.asarray(r["person_labels"])
    probs = {arm: np.mean(np.asarray(v), axis=0) for arm, v in r["reps"].items()}
    probs["S3_mean_logodds"] = ensemble(probs["PRIMARY_w2v_mid_lr"], probs["S1_egemaps_lr"])
    res = {"n_recordings": r["n_recordings"], "n_persons": r["n_persons"], "arms": {}}
    for arm, p in probs.items():
        m = metrics(ys, p, subs, classes)
        if arm != "PRIMARY_w2v_mid_lr":
            m["note"] = "secondary; not a selection-free estimate"
        if arm in r["chosen_C"]:
            m["C_per_fold"] = [c["C"] for c in r["chosen_C"][arm]]
        res["arms"][arm] = m
    prim = correct_vec(ys, probs["PRIMARY_w2v_mid_lr"], classes)
    if task != "dialogue_pd_vs_hc":
        d7 = load_task(task)
        s7, y7, rep7 = person_oof(d7, task, "selected")
        p7 = np.mean(rep7, axis=0)
        common = [list(s7).index(s) for s in subs]
        assert all(str(a) == str(b) for a, b in zip(np.asarray(y7)[common], ys))
        res["mcnemar_vs_round7_selected"] = mcnemar_exact(prim, correct_vec(ys, p7[common], classes))
        s6, _y6, p6, _m6 = round6_svm_persons(task)
        c6 = [list(s6).index(s) for s in subs]
        res["mcnemar_vs_round6_unsegmented_VA"] = mcnemar_exact(prim, correct_vec(ys, np.asarray(p6)[c6], classes))
        res["persons_missing_vs_round6"] = int(len(s6) - len(subs))
    res["_person_probs"] = {"persons": subs, "labels": ys, "probs": probs["PRIMARY_w2v_mid_lr"]}
    return res


def fusion(rt: dict, rd: dict) -> dict:
    def pmap(r):
        p = np.mean(np.asarray(r["reps"]["PRIMARY_w2v_mid_lr"]), axis=0)[:, 1]
        return {s: (lab, pr) for s, lab, pr in zip(r["persons"], r["person_labels"], p)}
    a, b = pmap(rt), pmap(rd)
    both = sorted(set(a) & set(b))
    ys = np.asarray([a[s][0] for s in both])
    lo = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))  # noqa: E731
    z = np.array([(lo(a[s][1]) + lo(b[s][1])) / 2 for s in both])
    p1 = 1 / (1 + np.exp(-z))
    P = np.column_stack([1 - p1, p1])
    return {"persons_both": len(both), "fused": metrics(ys, P, np.asarray(both), np.asarray(rt["classes"]))}


def fmt(m: dict) -> str:
    ci_a = m["accuracy_ci_clopper_pearson"]
    s = f"acc {m['accuracy']:.3f} [{ci_a[0]:.3f}, {ci_a[1]:.3f}] ({m['correct']}), floor {m['majority_floor']:.3f}"
    if "sensitivity" in m:
        s += f", sens {m['sensitivity']:.3f}, spec {m['specificity']:.3f}"
    if "balanced_accuracy" in m:
        s += f", bal acc {m['balanced_accuracy']:.3f}"
    ci = m.get("auc_ci", [float("nan")] * 2)
    return s + f", AUC {m['auc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main() -> None:
    warnings.filterwarnings("ignore")
    for p in (SUMMARY, METRICS):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    raw = {}
    for t in TASKS:
        raw[t] = run_task(t)
        print(f"{t}: done", flush=True)
    res = {t: evaluate(t, raw[t]) for t in TASKS}
    fus = fusion(raw["text_pd_vs_hc"], raw["dialogue_pd_vs_hc"])
    lines = ["NeuroTrace Round 8 - PART V8 (voice) summary", "=" * 60, "", "PROVENANCE",
             "Rules fixed before running: see the docstring of scripts/r8_voice.py (written before any Round 8",
             "number). Primary = recording-mean wav2vec2-base layer-6 embedding + LR (C by inner GroupKFold(3)).",
             "Disclosure: this primary was chosen after Round 7 on the same persons and folds, so it is not",
             "independent of earlier rounds; only external data can remove that. No earlier file was overwritten.",
             f"Run on {date.today().isoformat()}.", ""]
    for t in TASKS:
        r = res[t]
        lines.append(f"[{t}] {r['n_recordings']} recordings, {r['n_persons']} persons")
        for arm, m in r["arms"].items():
            tag = "" if arm.startswith("PRIMARY") else "  [secondary; not a selection-free estimate]"
            lines.append(f"    {arm:22s} {fmt(m)}{tag}")
        for key in ("mcnemar_vs_round7_selected", "mcnemar_vs_round6_unsegmented_VA"):
            if key in r:
                lines.append(f"    McNemar PRIMARY {key[8:]}: {r[key]}")
        if "persons_missing_vs_round6" in r:
            lines.append(f"    persons in Round 6 but absent here (no full window): {r['persons_missing_vs_round6']}")
    lines += ["", "WITHIN-PERSON FUSION (secondary): ReadText + SpontaneousDialogue, PRIMARY, mean person log-odds",
              f"  persons in both {fus['persons_both']}: fused {fmt(fus['fused'])}"]
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    METRICS.write_text(json.dumps({"tasks": strip_private(res), "fusion": fus}, indent=1, default=json_default),
                       encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
