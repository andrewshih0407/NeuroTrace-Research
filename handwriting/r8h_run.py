"""
Round 8 PART H8 runner (rules in r8h_common.py). Checkpoints in results_cv/_round8_partial.
  h81  Zham spiral + wave per-person fusion of the Round 7 out-of-fold probabilities (no new fitting).
  h82  nested decision threshold for each cohort, then both fusions.
USAGE  python r8h_run.py
"""
import json
import os

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

import r6_common as r6
from ensemble_cv import _folds
from improve_cv import subject_collapse
from r5_variants import build_variants
from r7h_run import candidate_features, candidate_probs
from r8h_common import CANDIDATES, COHORTS, FUSIONS, N_BOOT, N_INNER, PARTIAL, R7_PARTIAL, REPEATS
from round4 import block, fused_A, sigmoid
from round5 import exact_mcnemar, load_cohort, subject_level


def _ckpt(name):
    return os.path.join(PARTIAL, f"{name}.json")


def load(name):
    p = _ckpt(name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def save(name, obj):
    tmp = _ckpt(name) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=r6._default)
    os.replace(tmp, _ckpt(name))


def r7_reps(cohort):
    return dict(np.load(os.path.join(R7_PARTIAL, f"h73_{cohort}_reps.npz"), allow_pickle=True))


def r7_log(cohort):
    with open(os.path.join(R7_PARTIAL, f"h73_{cohort}.json"), encoding="utf-8") as fh:
        return json.load(fh)["selection_log"]


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# ------------------------------------------------------------- H8.1 ---
def check_zham_linkage():
    s, w = load_cohort("spiral"), load_cohort("wave")
    ls = {g: int(y) for g, y in zip(s["g"], s["y"])}
    lw = {g: int(y) for g, y in zip(w["g"], w["y"])}
    assert set(ls) == set(lw), "Zham spiral and wave person codes differ"
    assert all(ls[k] == lw[k] for k in ls), "a Zham person code has different labels in spiral and wave"
    return {"persons": len(ls), "pd": sum(ls.values()), "healthy": len(ls) - sum(ls.values())}


def fusion_block(a, b, key):
    ca, cb = load_cohort(a), load_cohort(b)
    ra, rb = r7_reps(a), r7_reps(b)
    _subs, sy, sp = fused_A(list(ra[key]), list(rb[key]), ca, cb)
    return sy, sp


def stage_h81():
    if (done := load("h81_zham_fusion")) is not None:
        return done
    out = {"linkage": check_zham_linkage()}
    sy, sp = fusion_block("spiral", "wave", "selected")
    pred = (sp >= 0.5).astype(int)
    out["selected"] = block(sy, sp, pred, N_BOOT)
    for single in ("spiral", "wave"):
        _sy, sps = subject_level(load_cohort(single), list(r7_reps(single)["selected"]))
        assert list(_sy) == list(sy), "person order differs between fusion and single drawing"
        out["selected"][f"mcnemar_vs_{single}_alone"] = exact_mcnemar(pred == sy, (sps >= 0.5).astype(int) == sy)
    for c in CANDIDATES:
        csy, csp = fusion_block("spiral", "wave", c)
        out[c] = block(csy, csp, (csp >= 0.5).astype(int), N_BOOT)
        out[c]["note"] = "not a selection-free estimate"
    save("h81_zham_fusion", out)
    return out


# ------------------------------------------------------------- H8.2 ---
def best_threshold(sy, sp):
    u = np.unique(sp)
    cuts = sorted(set(((u[:-1] + u[1:]) / 2).tolist()) | {0.5})
    scores = [balanced_accuracy_score(sy, (sp >= t).astype(int)) for t in cuts]
    top = max(scores)
    return min((t for t, s in zip(cuts, scores) if s == top), key=lambda t: abs(t - 0.5))


def strokes_paths(cohort):
    paths, _qc = build_variants(cohort, load_cohort(cohort)["paths"], r6.VARIANT_ROOT_R5)
    return paths["strokes_only"]


def cohort_shifted(cohort):
    """Per repeat image-level shifted log-odds logit(p) - logit(t_fold) of the Round 7 selected model."""
    if (done := load(f"h82_{cohort}")) is not None:
        return done
    d = load_cohort(cohort)
    y, g = d["y"], d["g"]
    feats = candidate_features(cohort, strokes_paths(cohort), "strokes_r5")
    sel_prob = r7_reps(cohort)["selected"]
    sel_log = {(e["repeat"], e["fold"]): e["selected"] for e in r7_log(cohort)}
    shifted = np.zeros((REPEATS, len(y)))
    thresholds = []
    for r in range(REPEATS):
        for k, (tr, te) in enumerate(_folds(y, g, r)):
            sel = sel_log[(r, k)]
            inner = np.zeros(len(tr))
            for a, b in GroupKFold(n_splits=N_INNER).split(tr, y[tr], g[tr]):
                assert set(g[tr][a]).isdisjoint(set(g[tr][b])), "inner person leak"
                inner[b] = candidate_probs(feats, y, tr[a], tr[b])[sel]
            _s, isy, isp = subject_collapse(g[tr], y[tr], inner)
            t = best_threshold(isy, isp)
            thresholds.append({"repeat": r, "fold": k, "selected": sel, "threshold": t})
            shifted[r, te] = logit(sel_prob[r, te]) - logit(t)
    done = {"thresholds": thresholds, "shifted": shifted.tolist()}
    save(f"h82_{cohort}", done)
    return done


def person_shifted(cohort, shifted_rep):
    d = load_cohort(cohort)
    subs, sy, _ = subject_collapse(d["g"], d["y"], np.zeros(len(d["y"])))
    s = [float(np.mean(shifted_rep[d["g"] == p])) for p in subs]
    return subs, sy, np.asarray(s)


def evaluate_shifted(per_rep_scores, sy):
    score = np.mean(per_rep_scores, axis=0)
    return block(sy, sigmoid(score), (score >= 0).astype(int), N_BOOT)


def stage_h82():
    if (done := load("h82_results")) is not None:
        return done
    out = {}
    person = {}
    for c in COHORTS:
        sh = np.asarray(cohort_shifted(c)["shifted"])
        reps = [person_shifted(c, sh[r]) for r in range(REPEATS)]
        subs, sy = reps[0][0], reps[0][1]
        person[c] = (subs, sy, [x[2] for x in reps])
        res = evaluate_shifted([x[2] for x in reps], sy)
        _sy, sp7 = subject_level(load_cohort(c), list(r7_reps(c)["selected"]))
        pred = (np.mean([x[2] for x in reps], axis=0) >= 0).astype(int)
        res["mcnemar_vs_round7_selected"] = exact_mcnemar(pred == sy, (sp7 >= 0.5).astype(int) == sy)
        res["thresholds"] = [t["threshold"] for t in cohort_shifted(c)["thresholds"]]
        out[c] = res
    for name, (a, b) in FUSIONS.items():
        sa, ya, pa = person[a]
        sb, yb, pb = person[b]
        assert list(sa) == list(sb) and list(ya) == list(yb), f"{name}: person sets differ"
        out[name] = evaluate_shifted([(x + z) / 2 for x, z in zip(pa, pb)], ya)
    save("h82_results", out)
    return out


def main():
    h81 = stage_h81()
    s = h81["selected"]
    print(f"H8.1 Zham fusion: persons {h81['linkage']}; acc {s['accuracy']:.3f} AUC {s['auc']:.3f}", flush=True)
    h82 = stage_h82()
    for k, v in h82.items():
        print(f"H8.2 {k}: acc {v['accuracy']:.3f} AUC {v['auc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
