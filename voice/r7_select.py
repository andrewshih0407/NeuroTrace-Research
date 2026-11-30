"""Round 7 V7 nested model selection (rule in r7_common.py docstring).

Outer folds: StratifiedGroupKFold(5, shuffle, seed) on the task's RECORDINGS with the Round 6 inputs, so the
person folds are exactly the Round 6 folds; windows inherit their recording's fold.
Inner: GroupKFold(3) by person on the outer-training windows; every (family, grid point) scored by
person-level balanced accuracy of mean window probabilities. Checkpoint per (task, seed, fold).
USAGE  python r7_select.py <task> [<task> ...]
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURE_NAMES, N_OUTER, SEEDS  # noqa: E402
from r7_common import (FAMILIES, R7_CKPT, VA_DROP, VB_DATASET_NAMES, VB_PRAAT_NAMES,  # noqa: E402
                       VC_DROP_PREFIXES, VOWEL_TASKS, family_features, family_grid, json_default)
from r7_features import HAND_DIR, dataset_columns, rec_key, task_recordings  # noqa: E402

SSL_DIR = HAND_DIR.parent / "ssl"
N_INNER = 3
N_JOBS = 2  # was 4; lowered after two out-of-memory stops (does not change results)
FOLD_DIR = R7_CKPT / "folds"
FOLD_DIR.mkdir(parents=True, exist_ok=True)


# ---- data ---------------------------------------------------------------------------
def load_task(task: str) -> dict:
    t = task_recordings(task)
    ds_cols = dataset_columns() if task in VOWEL_TASKS else None
    sets: dict[str, list] = {k: [] for k in ("VA", "VB", "VC", "w2v_final", "w2v_mid", "wavlm_final", "wavlm_mid")}
    rec_of_win, vc_names = [], None
    for i, p in enumerate(t["paths"]):
        h = np.load(HAND_DIR / f"{rec_key(p)}.npz")
        n = int(h["n"])
        if n == 0:
            continue
        vb = h["VB"]
        if ds_cols is not None:
            rec = Path(p).stem.split("_", 1)[0]
            vb = np.hstack([vb, np.tile(np.asarray(ds_cols.get(rec, [np.nan] * 4), float), (n, 1))])
        sets["VA"].append(h["VA"]); sets["VB"].append(vb); sets["VC"].append(h["VC"])
        vc_names = [str(x) for x in h["vc_names"]]
        for m in ("w2v", "wavlm"):
            s = np.load(SSL_DIR / f"{m}_{rec_key(p)}.npz")
            assert int(s["n"]) == n, f"window count mismatch {p}"
            sets[f"{m}_final"].append(s["final"]); sets[f"{m}_mid"].append(s["mid"])
        rec_of_win += [i] * n
    X = {k: np.vstack(v).astype(np.float64) for k, v in sets.items()}
    X["VE"] = np.hstack([X["VB"], X["VC"]])
    vb_names = VB_PRAAT_NAMES + (VB_DATASET_NAMES if ds_cols is not None else [])
    names = {"VA": list(FEATURE_NAMES), "VB": vb_names, "VC": vc_names, "VE": vb_names + vc_names}
    rec_of_win = np.asarray(rec_of_win)
    return {**t, "X": X, "names": names, "rec_of_win": rec_of_win,
            "y_win": t["labels"][rec_of_win], "g_win": t["groups"][rec_of_win],
            "n_recordings_without_window": int(len(t["paths"]) - len(set(rec_of_win.tolist())))}


def reduced_columns(fset: str, names: dict) -> np.ndarray | None:
    """Columns kept for the duration/RMS/loudness ablation; None = no such feature in this set."""
    if fset == "VA":
        keep = [n not in VA_DROP for n in names["VA"]]
    elif fset in ("VC", "VE"):
        keep = [not n.startswith(VC_DROP_PREFIXES) for n in names[fset]]
    else:
        return None
    return np.flatnonzero(keep)


# ---- models -------------------------------------------------------------------------
def make(family: str, cfg: dict):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    steps = [] if family.startswith("VD_") else [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
    steps.append(("sc", StandardScaler()))
    if family.endswith("_svm"):
        steps.append(("clf", SVC(kernel="rbf", C=cfg["C"], gamma=cfg["gamma"], probability=True, random_state=42)))
    else:
        steps.append(("clf", LogisticRegression(C=cfg["C"], max_iter=5000)))
    return Pipeline(steps)


def fit_predict(family: str, cfg: dict, Xtr, ytr, Xte, classes) -> np.ndarray:
    warnings.filterwarnings("ignore")
    m = make(family, cfg).fit(Xtr, ytr)
    p = m.predict_proba(Xte)
    out = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(m.classes_):
        out[:, list(classes).index(c)] = p[:, j]
    return out


def person_scores(P: np.ndarray, y: np.ndarray, g: np.ndarray):
    subs = np.unique(g)
    ys = np.array([y[g == s][0] for s in subs])
    ps = np.vstack([P[g == s].mean(axis=0) for s in subs])
    return subs, ys, ps


def predict_labels(ps: np.ndarray, classes) -> np.ndarray:
    if len(classes) == 2:
        return np.where(ps[:, 1] >= 0.5, classes[1], classes[0])
    return np.asarray(classes)[ps.argmax(axis=1)]


def bal_acc(ys, ps, classes) -> float:
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(ys, predict_labels(ps, classes)))


# ---- one outer fold -------------------------------------------------------------------
def inner_search(d: dict, tr_w: np.ndarray, configs: list[tuple[str, dict]], cols: dict | None = None) -> list[float]:
    """Person-level balanced accuracy of every configuration by inner GroupKFold(3) on tr_w."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupKFold
    y, g, classes = d["y_win"][tr_w], d["g_win"][tr_w], d["classes"]
    folds = list(GroupKFold(n_splits=N_INNER).split(tr_w, y, g))
    for a, b in folds:
        assert not set(g[a]) & set(g[b]), "inner fold person leak"

    def X_of(fam):
        X = d["X"][family_features(fam)][tr_w]
        return X if cols is None or cols.get(fam) is None else X[:, cols[fam]]

    jobs = [(ci, k) for ci in range(len(configs)) for k in range(N_INNER)]
    res = Parallel(n_jobs=N_JOBS)(
        delayed(fit_predict)(configs[ci][0], configs[ci][1], X_of(configs[ci][0])[folds[k][0]], y[folds[k][0]],
                             X_of(configs[ci][0])[folds[k][1]], classes) for ci, k in jobs)
    oof = [np.full((len(tr_w), len(classes)), np.nan) for _ in configs]
    for (ci, k), P in zip(jobs, res):
        oof[ci][folds[k][1]] = P
    scores = []
    for ci in range(len(configs)):
        _s, ys, ps = person_scores(oof[ci], y, g)
        scores.append(bal_acc(ys, ps, classes))
    return scores


def run_fold(d: dict, task: str, seed: int, fold: int, tr_w: np.ndarray, te_w: np.ndarray) -> dict:
    configs = [(f, c) for f in FAMILIES for c in family_grid(f)]
    t0 = time.time()
    scores = inner_search(d, tr_w, configs)
    best_by_family = {}
    for f in FAMILIES:
        idx = [i for i, (ff, _c) in enumerate(configs) if ff == f]
        best_by_family[f] = idx[int(np.argmax([scores[i] for i in idx]))]
    sel = int(np.argmax(scores))                       # first maximum = family order, then grid order
    sel_family = configs[sel][0]
    assert best_by_family[sel_family] == sel
    classes = d["classes"]
    fam_probs = {}
    for f, ci in best_by_family.items():
        X = d["X"][family_features(f)]
        fam_probs[f] = fit_predict(f, configs[ci][1], X[tr_w], d["y_win"][tr_w], X[te_w], classes)
    # confound ablation: the selected family re-searched and refit without duration/RMS/loudness features
    fset = family_features(sel_family)
    cols = reduced_columns(fset, d["names"]) if not sel_family.startswith("VD_") else None
    abl = {"family": sel_family, "applicable": cols is not None}
    if cols is not None:
        fam_cfgs = [(sel_family, c) for c in family_grid(sel_family)]
        s2 = inner_search(d, tr_w, fam_cfgs, cols={sel_family: cols})
        b2 = int(np.argmax(s2))
        X = d["X"][fset][:, cols]
        abl.update(config=fam_cfgs[b2][1], inner_bal_acc=s2[b2], n_features=int(len(cols)),
                   probs=fit_predict(sel_family, fam_cfgs[b2][1], X[tr_w], d["y_win"][tr_w], X[te_w], classes))
    return {"task": task, "seed": seed, "fold": fold, "seconds": time.time() - t0,
            "test_windows": te_w, "inner_scores": scores,
            "configs": [{"family": f, **c} for f, c in configs],
            "best_by_family": {f: {"index": i, "config": configs[i][1], "inner_bal_acc": scores[i]}
                               for f, i in best_by_family.items()},
            "selected": {"index": sel, "family": sel_family, "config": configs[sel][1], "inner_bal_acc": scores[sel]},
            "family_probs": fam_probs, "ablation": abl}


def outer_folds(d: dict, seed: int):
    from sklearn.model_selection import StratifiedGroupKFold
    n_rec = len(d["paths"])
    skf = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
    for tr, te in skf.split(np.zeros((n_rec, 1)), d["labels"], d["groups"]):
        assert not set(d["groups"][tr]) & set(d["groups"][te]), "outer fold person leak"
        yield np.flatnonzero(np.isin(d["rec_of_win"], tr)), np.flatnonzero(np.isin(d["rec_of_win"], te)), te


def fold_file(task: str, seed: int, fold: int) -> Path:
    return FOLD_DIR / f"{task}_s{seed}_f{fold}.json"


def run_task(task: str) -> None:
    d = load_task(task)
    print(f"{task}: {len(d['paths'])} recordings, {len(d['y_win'])} windows, "
          f"{len(np.unique(d['g_win']))} persons with windows, "
          f"{d['n_recordings_without_window']} recordings without a full window", flush=True)
    for seed in SEEDS:
        for k, (tr_w, te_w, te_rec) in enumerate(outer_folds(d, seed)):
            fp = fold_file(task, seed, k)
            if fp.exists():
                continue
            r = run_fold(d, task, seed, k, tr_w, te_w)
            r["test_recordings"] = te_rec
            tmp = fp.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, default=json_default), encoding="utf-8")
            tmp.replace(fp)
            print(f"  {task} seed {seed} fold {k}: selected {r['selected']['family']} {r['selected']['config']} "
                  f"(inner bal acc {r['selected']['inner_bal_acc']:.3f}), {r['seconds']:.0f} s", flush=True)
    print(f"{task} done", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    for name in sys.argv[1:]:
        run_task(name)
