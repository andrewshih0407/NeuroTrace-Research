"""Grouped nested CV engine and pre-registered metrics for Round 6 PART V."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (BOOT_SEED, CONDITION_NAMES, FEATURE_NAMES, INNER_SCORING, N_BOOT, N_INNER, N_OUTER, SEEDS,
                    SVM_GRID, TASKS, THRESHOLD, list_recordings, load_ckpt)
from v2_v3_dups_ids import person_key


# ---- data assembly ----------------------------------------------------------
def task_table(task: str, feature_set: str = "features", dedup: bool = True, vowel: str | None = None) -> dict:
    """Recordings of one task. feature_set: 'features' (33), 'ablation' (30), 'conditions' (6)."""
    spec = TASKS[task]
    v2, v4 = load_ckpt("v2_duplicates"), load_ckpt("v4_features")
    dropped = set(v2["files_dropped_as_duplicates"]) if dedup else set()
    X, y, g, paths, ds = [], [], [], [], []
    for r in list_recordings():
        if r["source"] != spec["source"] or r["label"] not in spec["labels"] or r["path"] in dropped:
            continue
        if vowel and r["vowel"] != vowel:
            continue
        f = v4["rows"][r["path"]]
        if f["features"] is None:
            continue                      # extractor rejected (< 1 s): the 0.01 s _LF glottal pulses
        if feature_set == "conditions":
            x = f["conditions"]
        elif feature_set == "ablation":
            x = [v for n, v in zip(FEATURE_NAMES, f["features"]) if n not in ("duration", "rms_mean", "rms_std")]
        else:
            x = f["features"]
        X.append(x); y.append(r["label"]); g.append(v2["person_group"][person_key(r)])
        paths.append(r["path"]); ds.append(r["dataset"])
    names = {"features": FEATURE_NAMES, "conditions": CONDITION_NAMES,
             "ablation": [n for n in FEATURE_NAMES if n not in ("duration", "rms_mean", "rms_std")]}[feature_set]
    return {"X": np.asarray(X, float), "y": np.asarray(y), "groups": np.asarray(g), "paths": paths,
            "datasets": ds, "classes": np.asarray(spec["labels"]), "feature_names": names}


# ---- models -----------------------------------------------------------------
def make_model(kind: str, seed: int = 42):
    if kind == "svm":
        return Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=seed))])
    if kind == "logreg":
        return Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=5000))])
    if kind == "majority":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(kind)


def fit_model(kind: str, X, y, groups, inner=None):
    """SVM is tuned by GridSearchCV inside the given training data only."""
    if kind != "svm":
        return make_model(kind).fit(X, y), None
    cv = inner if inner is not None else GroupKFold(n_splits=N_INNER)
    gs = GridSearchCV(make_model("svm"), SVM_GRID, cv=cv, scoring=INNER_SCORING, n_jobs=-1)
    if groups is None:
        gs.fit(X, y)
    else:
        gs.fit(X, y, groups=groups)
    return gs.best_estimator_, {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}


def aligned_proba(model, X, classes) -> np.ndarray:
    p = model.predict_proba(X)
    out = np.zeros((len(X), len(classes)))
    for j, c in enumerate(model.classes_):
        out[:, list(classes).index(c)] = p[:, j]
    return out


def grouped_cv(t: dict, kind: str) -> dict:
    X, y, g, classes = t["X"], t["y"], t["groups"], t["classes"]
    per_repeat, params, n_folds = [], [], 0
    for seed in SEEDS:
        oof = np.full((len(y), len(classes)), np.nan)
        outer = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        for tr, te in outer.split(X, y, g):
            assert not set(g[tr]) & set(g[te]), "person in both train and test"
            model, bp = fit_model(kind, X[tr], y[tr], g[tr])
            oof[te] = aligned_proba(model, X[te], classes)
            params.append(bp); n_folds += 1
        assert not np.isnan(oof).any()
        per_repeat.append(oof)
    return {"proba_mean": np.mean(per_repeat, axis=0), "per_repeat": per_repeat, "best_params": params,
            "n_outer_folds": n_folds, "leakage_assert": "passed: no person in both train and test in any outer fold"}


# ---- metrics ----------------------------------------------------------------
def cp_ci(k: int, n: int) -> list[float]:
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return [float(ci.low), float(ci.high)]


def auc_score(y_idx: np.ndarray, P: np.ndarray, n_classes: int) -> float:
    if n_classes == 2:
        return float(roc_auc_score(y_idx, P[:, 1]))
    return float(roc_auc_score(y_idx, P, multi_class="ovr", average="macro", labels=list(range(n_classes))))


def subject_level(y: np.ndarray, P: np.ndarray, groups: np.ndarray):
    subs = sorted(set(groups))
    ys, ps = [], []
    for s in subs:
        m = groups == s
        labs = set(y[m])
        assert len(labs) == 1, f"person {s} has mixed labels {labs}"
        ys.append(labs.pop()); ps.append(P[m].mean(axis=0))
    return np.asarray(subs), np.asarray(ys), np.asarray(ps)


def bootstrap_auc(y_idx, P, unit_groups, n_classes) -> dict:
    """Participant bootstrap: resample persons with replacement, keep all their units."""
    rng = np.random.default_rng(BOOT_SEED)
    persons = np.unique(unit_groups)
    idx_by_person = {p: np.flatnonzero(unit_groups == p) for p in persons}
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(persons, size=len(persons), replace=True)
        idx = np.concatenate([idx_by_person[p] for p in pick])
        if len(np.unique(y_idx[idx])) < n_classes:
            continue
        vals.append(auc_score(y_idx[idx], P[idx], n_classes))
    return {"auc_ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "valid_draws": len(vals)}


def metrics(y: np.ndarray, P: np.ndarray, unit_groups: np.ndarray, classes: np.ndarray) -> dict:
    """y, P are per unit (person or recording); unit_groups gives the person of each unit."""
    k_cls = len(classes)
    y_idx = np.array([list(classes).index(v) for v in y])
    if k_cls == 2:
        pred = (P[:, 1] >= THRESHOLD).astype(int)
    else:
        pred = P.argmax(axis=1)
    correct = pred == y_idx
    n, k = len(y), int(correct.sum())
    counts = {c: int((y == c).sum()) for c in classes}
    persons_by_class = {c: int(len(np.unique(unit_groups[y == c]))) for c in classes}
    out = {"n_units": n, "units_by_class": counts, "n_persons": int(len(np.unique(unit_groups))),
           "persons_by_class": persons_by_class, "majority_floor": max(counts.values()) / n,
           "accuracy": k / n, "accuracy_ci_clopper_pearson": cp_ci(k, n), "correct": f"{k}/{n}"}
    cm = confusion_matrix(y_idx, pred, labels=list(range(k_cls)))
    out["confusion_rows_true_cols_pred"] = cm.tolist()
    out["class_order"] = list(classes)
    try:
        out["auc"] = auc_score(y_idx, P, k_cls)
        out.update(bootstrap_auc(y_idx, P, unit_groups, k_cls))
    except ValueError as e:
        out["auc"], out["auc_error"] = None, str(e)
    if k_cls == 2:
        tp, fn, fp, tn = cm[1, 1], cm[1, 0], cm[0, 1], cm[0, 0]
        out["sensitivity"] = float(tp / (tp + fn)) if tp + fn else None
        out["specificity"] = float(tn / (tn + fp)) if tn + fp else None
        out["positive_class"] = str(classes[1])
    else:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_idx, pred))
        out["macro_ovr_auc"] = out["auc"]
        out["per_class_recall"] = {str(c): float(cm[i, i] / cm[i].sum()) for i, c in enumerate(classes)}
    out["_correct_vector"] = correct.astype(int).tolist()
    return out


def mcnemar_exact(correct_a: list[int], correct_b: list[int]) -> dict:
    a, b = np.asarray(correct_a), np.asarray(correct_b)
    only_a = int(((a == 1) & (b == 0)).sum())
    only_b = int(((a == 0) & (b == 1)).sum())
    p = 1.0 if only_a + only_b == 0 else float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)
    return {"reference_only_correct": only_a, "other_only_correct": only_b, "p_exact_two_sided": p}


def evaluate_cv(t: dict, cv: dict) -> dict:
    """Subject-level and recording-level metrics from mean OOF probabilities over the 3 repeats."""
    subs, ys, ps = subject_level(t["y"], cv["proba_mean"], t["groups"])
    return {"subject_level": metrics(ys, ps, subs, t["classes"]),
            "recording_level": metrics(t["y"], cv["proba_mean"], t["groups"], t["classes"])}


def strip_private(d):
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not k.startswith("_")}
    if isinstance(d, list):
        return [strip_private(v) for v in d]
    return d
