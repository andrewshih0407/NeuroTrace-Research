"""
Label-permutation test for the headline VOICE models (evidence package): Round 8 PRIMARY on KCL ReadText, and
the ReadText + SpontaneousDialogue person fusion. Each permutation shuffles PERSON labels (class counts kept;
one shuffle shared by both KCL tasks) and reruns the whole pipeline: outer folds, inner C search, outer fit,
person scoring, fusion. p = (1 + #{perm AUC >= observed AUC}) / (1 + n_perm); n_perm 200; rng seed 2026. The
observed AUC is recomputed and must equal the saved Round 8 value. Output
<DATA_ROOT>/handwriting/results_cv/paper/permutation_<model>.json, never overwritten.
USAGE  python paper_permutation_voice.py
"""
from __future__ import annotations
import os  # added by packaging (DATA_ROOT)

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_voice as V  # noqa: E402

OUT = Path(os.path.join(os.environ.get("DATA_ROOT", "."), "handwriting", 'results_cv', 'paper'))
RNG = np.random.default_rng(2026)
N_PERM = 200


def person_probs(d, mat):
    recs, X = mat
    yr, gr = d["labels"][recs], d["groups"][recs]
    reps = []
    for seed in V.SEEDS:
        P = np.full((len(recs), len(d["classes"])), np.nan)
        for _trw, _tew, te_rec in V.outer_folds(d, seed):
            te = np.isin(recs, te_rec)
            C, _ = V.inner_C("w2v_mid", X[~te], yr[~te], gr[~te], d["classes"])
            P[te] = V.fit_proba("w2v_mid", C, X[~te], yr[~te], X[te], d["classes"])
        subs, ys, pp = V.person_mean(P, yr, gr)
        reps.append(pp[:, 1])
    return subs, ys, np.mean(reps, axis=0)


def relabel(d, mapping):
    d2 = dict(d)
    d2["labels"] = np.array([mapping[g] for g in d["groups"]])
    return d2


def logit(q):
    q = np.clip(q, 1e-7, 1 - 1e-7)
    return np.log(q / (1 - q))


def run(name, observed_fn, perm_fn):
    path = OUT / f"permutation_{name}.json"
    if path.exists():
        print(f"{name}: exists, skipped", flush=True)
        return
    obs = float(observed_fn())
    print(f"{name}: observed AUC {obs:.4f} (must equal the saved result)", flush=True)
    null = []
    for i in range(N_PERM):
        null.append(float(perm_fn()))
        if (i + 1) % 20 == 0:
            print(f"  {name}: {i + 1}/{N_PERM}", flush=True)
    p = (1 + sum(v >= obs for v in null)) / (1 + N_PERM)
    res = {"observed_auc": obs, "n_perm": N_PERM, "p_value": p, "null_mean": float(np.mean(null)),
           "null_95th": float(np.percentile(null, 95)), "null": null}
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{name}: null mean {res['null_mean']:.3f}, null 95th {res['null_95th']:.3f}, p = {p:.4f}", flush=True)


def main():
    warnings.filterwarnings("ignore")
    dt, dd = V.load_task("text_pd_vs_hc"), V.load_task("dialogue_pd_vs_hc")
    mt, md = V.rec_matrix(dt, "w2v_mid"), V.rec_matrix(dd, "w2v_mid")
    pos = dt["classes"][1]
    lab = {}
    for d in (dt, dd):
        for g, lb in zip(d["groups"], d["labels"]):
            assert lab.setdefault(g, lb) == lb, "person label differs between KCL tasks"
    persons = sorted(lab)

    def shuffle():
        return dict(zip(persons, RNG.permutation([lab[p] for p in persons])))

    def text_auc(d):
        _s, ys, p = person_probs(d, mt)
        return roc_auc_score(ys == pos, p)

    def fused_auc(d_t, d_d):
        st, yt, pt = person_probs(d_t, mt)
        sd, _yd, pdd = person_probs(d_d, md)
        a, b = dict(zip(st, zip(yt, pt))), dict(zip(sd, pdd))
        both = sorted(set(a) & set(b))
        return roc_auc_score([a[s][0] == pos for s in both], [(logit(a[s][1]) + logit(b[s])) / 2 for s in both])

    run("kcl_reading", lambda: text_auc(dt), lambda: text_auc(relabel(dt, shuffle())))

    def fused_perm():
        m = shuffle()
        return fused_auc(relabel(dt, m), relabel(dd, m))
    run("kcl_reading_dialogue", lambda: fused_auc(dt, dd), fused_perm)


if __name__ == "__main__":
    main()
