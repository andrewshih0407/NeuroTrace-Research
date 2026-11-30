"""
Label-permutation test for the headline HANDWRITING models (evidence package). For each permutation the PERSON
labels are shuffled (class counts kept; every image of a person gets that person's new label; for the Zham
fusion one shuffle is applied to both drawings) and the WHOLE pipeline is rerun unchanged: fold building,
inner selection, outer fit, person scoring, fusion. p = (1 + #{perm AUC >= observed AUC}) / (1 + n_perm).
Pre-stated: n_perm 200 (Zham fusion), 100 (HandPD meander, slower). rng seed 2026. The observed AUC is
recomputed here and must equal the saved Round 7/8 value (reproduction check). The KCL voice tests are in
voice_audit/scripts/paper_permutation_voice.py. Output results_cv/paper/permutation_<model>.json, never
overwritten.
USAGE  python paper_permutation.py
"""
import json
import os
import warnings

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
RNG = np.random.default_rng(2026)


def selected_reps(feats, y, g):
    reps = []
    for r in range(REPEATS):
        p = np.zeros(len(y))
        for tr, te in _folds(y, g, r):
            inner = {c: np.zeros(len(tr)) for c in CANDIDATES}
            for a, b in GroupKFold(n_splits=3).split(tr, y[tr], g[tr]):
                for c, q in candidate_probs(feats, y, tr[a], tr[b]).items():
                    inner[c][b] = q
            sel = CANDIDATES[int(np.argmax([subject_bal_acc(g[tr], y[tr], inner[c]) for c in CANDIDATES]))]
            p[te] = candidate_probs(feats, y, tr, te)[sel]
        reps.append(p)
    return reps


def single_auc(feats, y, g):
    _s, sy, sp = subject_collapse(g, y, np.mean(selected_reps(feats, y, g), axis=0))
    return roc_auc_score(sy, sp)


def fusion_auc(fa, ya, ga, fb, yb, gb):
    ra, rb = selected_reps(fa, ya, ga), selected_reps(fb, yb, gb)
    total = None
    for pa, pb in zip(ra, rb):
        la, ly = subj_logit(ga, ya, pa)
        lb, _ = subj_logit(gb, yb, pb)
        subs, fp = fuse(la, lb)
        total = fp if total is None else total + fp
    return roc_auc_score([ly[s] for s in subs], total / len(ra))


def relabel(g, mapping):
    return np.array([mapping[s] for s in g])


def shuffled_mapping(g, y):
    subs = sorted(set(g))
    lab = np.array([int(y[g == s][0]) for s in subs])
    return dict(zip(subs, RNG.permutation(lab)))


def run(name, observed_fn, perm_fn, n_perm):
    path = os.path.join(OUT, f"permutation_{name}.json")
    if os.path.exists(path):
        print(f"{name}: exists, skipped", flush=True)
        return
    obs = float(observed_fn())
    print(f"{name}: observed AUC {obs:.4f} (must equal the saved result)", flush=True)
    null = []
    for i in range(n_perm):
        null.append(float(perm_fn()))
        if (i + 1) % 20 == 0:
            print(f"  {name}: {i + 1}/{n_perm}", flush=True)
    p = (1 + sum(v >= obs for v in null)) / (1 + n_perm)
    res = {"observed_auc": obs, "n_perm": n_perm, "p_value": p, "null_mean": float(np.mean(null)),
           "null_95th": float(np.percentile(null, 95)), "null": null}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(f"{name}: null mean {res['null_mean']:.3f}, null 95th {res['null_95th']:.3f}, p = {p:.4f}", flush=True)


def main():
    warnings.filterwarnings("ignore")
    zs, zw = load_cohort("spiral"), load_cohort("wave")
    fs = candidate_features("spiral", strokes_paths("spiral"), "strokes_r5")
    fw = candidate_features("wave", strokes_paths("wave"), "strokes_r5")

    def zham_perm():
        m = shuffled_mapping(zs["g"], zs["y"])
        return fusion_auc(fs, relabel(zs["g"], m), zs["g"], fw, relabel(zw["g"], m), zw["g"])
    run("zham_fusion", lambda: fusion_auc(fs, zs["y"], zs["g"], fw, zw["y"], zw["g"]), zham_perm, 200)

    hm = load_cohort("meander")
    fm = candidate_features("meander", strokes_paths("meander"), "strokes_r5")
    run("handpd_meander", lambda: single_auc(fm, hm["y"], hm["g"]),
        lambda: single_auc(fm, relabel(hm["g"], shuffled_mapping(hm["g"], hm["y"])), hm["g"]), 100)


if __name__ == "__main__":
    main()
