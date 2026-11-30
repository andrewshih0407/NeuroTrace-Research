"""
NeuroTrace Round 10a (handwriting part): stronger evidence for the two headline handwriting models, Zham spiral +
wave per-person fusion and HandPD meander. Rules written 2026-11-30 (dated) BEFORE any Round 10 number existed.
Nothing below changes after seeing results; every number is reported. Outputs go to results_cv/paper/ under NEW
names (permutation1000_*.json, learning_curve_*.json); nothing earlier is overwritten.

A. 1000-PERMUTATION TESTS. Identical to paper_permutation.py (person labels shuffled with class counts kept; one
   shuffle shared by spiral and wave; the WHOLE pipeline rerun: outer folds, inner selection among the 4 Round 7
   candidates, outer fit, person scoring, fusion) except n_perm = 1000 and a FRESH rng seed 2027 (the Round 8
   200/100-permutation runs used 2026). p = (1 + #{null AUC >= observed}) / (1 + 1000), so the smallest possible
   p is 1/1001 = 0.000999. The observed AUC is recomputed and must equal the Round 8 permutation file's
   observed_auc to 1e-12, or the script stops.

B. LEARNING CURVES. Same outer folds (StratifiedGroupKFold(5) x 3 repeats) and same nested pipeline, but inside
   each outer TRAINING fold only a random subset of the training PERSONS is kept: fraction f in {0.25, 0.5, 0.75}
   of each class's training persons (rounded, at least 3 persons per class), 5 random draws per fraction (rng
   seed 3000 + draw; the subset depends only on draw, repeat, fold and the sorted training person ids, so for Zham
   the same persons are kept for spiral and wave when their folds coincide). f = 1.0 is the full pipeline (one
   run). The TEST folds are never subsampled. Reported per f: mean and SD over draws of the person-level AUC
   (mean over the 3 repeats of out-of-fold probabilities, as in the headline result). Interpretation fixed now:
   AUC rising with f is what learning from more people looks like; a flat curve at a high value from tiny
   training sets would be a warning sign of a shortcut. No pass/fail threshold.
USAGE  python paper_round10_hw.py perm zham_fusion | perm handpd_meander | lc
"""
import json
import os
import sys
import warnings
from datetime import datetime

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ensemble_cv import _folds
from improve_cv import subject_collapse
from r7h_common import CANDIDATES, REPEATS
from r7h_run import candidate_features, candidate_probs, subject_bal_acc
from r8h_run import strokes_paths
from round4 import fuse, subj_logit
from round5 import load_cohort

OUT = os.path.join("results_cv", "paper")
N_PERM = 1000
FRACTIONS = (0.25, 0.5, 0.75)
N_DRAWS = 5
MIN_PER_CLASS = 3


def subset_persons(g_tr, y_tr, frac, draw, rep, fold):
    """Training-person subset for one outer fold; deterministic in (draw, rep, fold, person ids)."""
    if frac >= 1.0:
        return None
    rng = np.random.default_rng([3000 + draw, rep, fold])
    keep = []
    for c in (0, 1):
        persons = sorted({s for s, lab in zip(g_tr, y_tr) if int(lab) == c})
        k = max(MIN_PER_CLASS, int(round(frac * len(persons))))
        keep += list(rng.choice(persons, size=min(k, len(persons)), replace=False))
    return set(keep)


def selected_reps(feats, y, g, frac=1.0, draw=0):
    reps = []
    for r in range(REPEATS):
        p = np.zeros(len(y))
        for k, (tr, te) in enumerate(_folds(y, g, r)):
            keep = subset_persons(g[tr], y[tr], frac, draw, r, k)
            if keep is not None:
                tr = tr[np.isin(g[tr], list(keep))]
            inner = {c: np.zeros(len(tr)) for c in CANDIDATES}
            for a, b in GroupKFold(n_splits=3).split(tr, y[tr], g[tr]):
                for c, q in candidate_probs(feats, y, tr[a], tr[b]).items():
                    inner[c][b] = q
            sel = CANDIDATES[int(np.argmax([subject_bal_acc(g[tr], y[tr], inner[c]) for c in CANDIDATES]))]
            p[te] = candidate_probs(feats, y, tr, te)[sel]
        reps.append(p)
    return reps


def single_auc(feats, y, g, frac=1.0, draw=0):
    _s, sy, sp = subject_collapse(g, y, np.mean(selected_reps(feats, y, g, frac, draw), axis=0))
    return float(roc_auc_score(sy, sp))


def fusion_auc(fa, ya, ga, fb, yb, gb, frac=1.0, draw=0):
    ra, rb = selected_reps(fa, ya, ga, frac, draw), selected_reps(fb, yb, gb, frac, draw)
    total = None
    for pa, pb in zip(ra, rb):
        la, ly = subj_logit(ga, ya, pa)
        lb, _ = subj_logit(gb, yb, pb)
        subs, fp = fuse(la, lb)
        total = fp if total is None else total + fp
    return float(roc_auc_score([ly[s] for s in subs], total / len(ra)))


def relabel(g, mapping):
    return np.array([mapping[s] for s in g])


def shuffled_mapping(rng, g, y):
    subs = sorted(set(g))
    lab = np.array([int(y[g == s][0]) for s in subs])
    return dict(zip(subs, rng.permutation(lab)))


def load_models():
    zs, zw = load_cohort("spiral"), load_cohort("wave")
    fs = candidate_features("spiral", strokes_paths("spiral"), "strokes_r5")
    fw = candidate_features("wave", strokes_paths("wave"), "strokes_r5")
    hm = load_cohort("meander")
    fm = candidate_features("meander", strokes_paths("meander"), "strokes_r5")

    def zham(frac=1.0, draw=0, mapping=None):
        ys = zs["y"] if mapping is None else relabel(zs["g"], mapping)
        yw = zw["y"] if mapping is None else relabel(zw["g"], mapping)
        return fusion_auc(fs, ys, zs["g"], fw, yw, zw["g"], frac, draw)

    def meander(frac=1.0, draw=0, mapping=None):
        y = hm["y"] if mapping is None else relabel(hm["g"], mapping)
        return single_auc(fm, y, hm["g"], frac, draw)

    return {"zham_fusion": (zham, zs), "handpd_meander": (meander, hm)}


def run_perm(name, fn, cohort):
    path = os.path.join(OUT, f"permutation1000_{name}.json")
    if os.path.exists(path):
        print(f"{name}: exists, skipped", flush=True)
        return
    saved = json.load(open(os.path.join(OUT, f"permutation_{name}.json"), encoding="utf-8"))["observed_auc"]
    obs = fn()
    if abs(obs - saved) > 1e-12:
        raise SystemExit(f"STOP: observed AUC {obs} does not reproduce saved {saved}")
    print(f"{name}: observed AUC {obs:.4f} reproduces saved value", flush=True)
    rng = np.random.default_rng(2027)
    null = []
    for i in range(N_PERM):
        null.append(fn(mapping=shuffled_mapping(rng, cohort["g"], cohort["y"])))
        if (i + 1) % 50 == 0:
            print(f"  {name}: {i + 1}/{N_PERM} {datetime.now():%H:%M}", flush=True)
    p = (1 + sum(v >= obs for v in null)) / (1 + N_PERM)
    res = {"observed_auc": obs, "n_perm": N_PERM, "rng_seed": 2027, "p_value": p,
           "null_mean": float(np.mean(null)), "null_95th": float(np.percentile(null, 95)),
           "null_max": float(np.max(null)), "null": null}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(f"{name}: null mean {res['null_mean']:.3f}, 95th {res['null_95th']:.3f}, max {res['null_max']:.3f}, "
          f"p = {p:.5f}", flush=True)


def run_lc(models):
    path = os.path.join(OUT, "learning_curve_handwriting.json")
    if os.path.exists(path):
        print("learning curve: exists, skipped", flush=True)
        return
    res = {}
    for name, (fn, _c) in models.items():
        rows = {"1.0": {"aucs": [fn()]}}
        for f in FRACTIONS:
            aucs = [fn(frac=f, draw=d) for d in range(N_DRAWS)]
            rows[str(f)] = {"aucs": aucs}
            print(f"{name} f={f}: AUC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f} {datetime.now():%H:%M}", flush=True)
        for v in rows.values():
            v["mean"], v["sd"] = float(np.mean(v["aucs"])), float(np.std(v["aucs"]))
        res[name] = rows
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("learning curve written", flush=True)


def main():
    warnings.filterwarnings("ignore")
    models = load_models()
    if sys.argv[1] == "perm":
        fn, cohort = models[sys.argv[2]]
        run_perm(sys.argv[2], fn, cohort)
    elif sys.argv[1] == "lc":
        run_lc(models)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
