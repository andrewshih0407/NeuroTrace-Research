"""
NeuroTrace Round 10a (voice part): stronger evidence for the headline KCL voice results (Round 8 PRIMARY on
ReadText; ReadText + SpontaneousDialogue person fusion). Rules written 2026-11-30 BEFORE any Round 10 number
existed; same rules as the handwriting part (NeuroTrace_Handwriting/paper_round10_hw.py):

A. 1000-PERMUTATION TESTS: identical to paper_permutation_voice.py (person labels shuffled, class counts kept,
   one shuffle shared by both KCL tasks; whole pipeline rerun incl. inner C search) except n_perm = 1000 and a
   fresh rng seed 2027. Observed AUC must reproduce the Round 8 permutation file's observed_auc to 1e-12.
B. LEARNING CURVE (ReadText PRIMARY): inside each outer training fold keep a fraction f in {0.25, 0.5, 0.75} of
   each class's training persons (rounded, at least 3 per class; 5 draws, rng [3000 + draw, seed, fold]);
   f = 1.0 is the full pipeline. Test folds never subsampled. Inner GroupKFold(3) for C runs on the kept persons.
   Reported: mean and SD over draws of the person-level AUC. No pass/fail threshold.
Outputs: NeuroTrace_Handwriting/results_cv/paper/permutation1000_kcl_*.json, learning_curve_voice.json (new names;
nothing overwritten).
USAGE  python paper_round10_voice.py perm kcl_reading | perm kcl_reading_dialogue | lc
"""
from __future__ import annotations
import os  # added by packaging (DATA_ROOT)

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_voice as V  # noqa: E402

OUT = Path(os.path.join(os.environ.get("DATA_ROOT", "."), "handwriting", 'results_cv', 'paper'))
N_PERM = 1000
FRACTIONS = (0.25, 0.5, 0.75)
N_DRAWS = 5
MIN_PER_CLASS = 3


def keep_persons(g_tr, y_tr, frac, draw, seed, fold):
    rng = np.random.default_rng([3000 + draw, seed, fold])
    keep = []
    for c in np.unique(y_tr):
        persons = sorted(set(g_tr[y_tr == c]))
        k = max(MIN_PER_CLASS, int(round(frac * len(persons))))
        keep += list(rng.choice(persons, size=min(k, len(persons)), replace=False))
    return np.isin(g_tr, keep)


def person_probs(d, mat, frac=1.0, draw=0):
    recs, X = mat
    yr, gr = d["labels"][recs], d["groups"][recs]
    reps = []
    for seed in V.SEEDS:
        P = np.full((len(recs), len(d["classes"])), np.nan)
        for k, (_trw, _tew, te_rec) in enumerate(V.outer_folds(d, seed)):
            te = np.isin(recs, te_rec)
            tr = np.flatnonzero(~te)
            if frac < 1.0:
                tr = tr[keep_persons(gr[tr], yr[tr], frac, draw, seed, k)]
            assert not set(gr[tr]) & set(gr[te]), "person leak"
            C, _ = V.inner_C("w2v_mid", X[tr], yr[tr], gr[tr], d["classes"])
            P[te] = V.fit_proba("w2v_mid", C, X[tr], yr[tr], X[te], d["classes"])
        subs, ys, pp = V.person_mean(P, yr, gr)
        reps.append(pp[:, 1])
    return subs, ys, np.mean(reps, axis=0)


def logit(q):
    q = np.clip(q, 1e-7, 1 - 1e-7)
    return np.log(q / (1 - q))


def relabel(d, mapping):
    d2 = dict(d)
    d2["labels"] = np.array([mapping[g] for g in d["groups"]])
    return d2


def setup():
    dt, dd = V.load_task("text_pd_vs_hc"), V.load_task("dialogue_pd_vs_hc")
    mt, md = V.rec_matrix(dt, "w2v_mid"), V.rec_matrix(dd, "w2v_mid")
    pos = dt["classes"][1]
    lab = {}
    for d in (dt, dd):
        for g, lb in zip(d["groups"], d["labels"]):
            assert lab.setdefault(g, lb) == lb, "person label differs between KCL tasks"

    def text_auc(mapping=None, frac=1.0, draw=0):
        d = dt if mapping is None else relabel(dt, mapping)
        _s, ys, p = person_probs(d, mt, frac, draw)
        return float(roc_auc_score(ys == pos, p))

    def fused_auc(mapping=None):
        d_t = dt if mapping is None else relabel(dt, mapping)
        d_d = dd if mapping is None else relabel(dd, mapping)
        st, yt, pt = person_probs(d_t, mt)
        sd, _yd, pdd = person_probs(d_d, md)
        a, b = dict(zip(st, zip(yt, pt))), dict(zip(sd, pdd))
        both = sorted(set(a) & set(b))
        return float(roc_auc_score([a[s][0] == pos for s in both],
                                   [(logit(a[s][1]) + logit(b[s])) / 2 for s in both]))

    return lab, {"kcl_reading": text_auc, "kcl_reading_dialogue": fused_auc}


def run_perm(name, fn, lab):
    path = OUT / f"permutation1000_{name}.json"
    if path.exists():
        print(f"{name}: exists, skipped", flush=True)
        return
    saved = json.loads((OUT / f"permutation_{name}.json").read_text(encoding="utf-8"))["observed_auc"]
    obs = fn()
    if abs(obs - saved) > 1e-12:
        raise SystemExit(f"STOP: observed AUC {obs} does not reproduce saved {saved}")
    print(f"{name}: observed AUC {obs:.4f} reproduces saved value", flush=True)
    rng = np.random.default_rng(2027)
    persons = sorted(lab)
    null = []
    for i in range(N_PERM):
        null.append(fn(mapping=dict(zip(persons, rng.permutation([lab[p] for p in persons])))))
        if (i + 1) % 50 == 0:
            print(f"  {name}: {i + 1}/{N_PERM} {datetime.now():%H:%M}", flush=True)
    p = (1 + sum(v >= obs for v in null)) / (1 + N_PERM)
    res = {"observed_auc": obs, "n_perm": N_PERM, "rng_seed": 2027, "p_value": p,
           "null_mean": float(np.mean(null)), "null_95th": float(np.percentile(null, 95)),
           "null_max": float(np.max(null)), "null": null}
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{name}: null mean {res['null_mean']:.3f}, 95th {res['null_95th']:.3f}, max {res['null_max']:.3f}, "
          f"p = {p:.5f}", flush=True)


def run_lc(fn):
    path = OUT / "learning_curve_voice.json"
    if path.exists():
        print("learning curve: exists, skipped", flush=True)
        return
    rows = {"1.0": {"aucs": [fn()]}}
    for f in FRACTIONS:
        rows[str(f)] = {"aucs": [fn(frac=f, draw=d) for d in range(N_DRAWS)]}
        print(f"kcl_reading f={f}: AUC {np.mean(rows[str(f)]['aucs']):.3f} {datetime.now():%H:%M}", flush=True)
    for v in rows.values():
        v["mean"], v["sd"] = float(np.mean(v["aucs"])), float(np.std(v["aucs"]))
    path.write_text(json.dumps({"kcl_reading": rows}, indent=1), encoding="utf-8")
    print("learning curve written", flush=True)


def main():
    warnings.filterwarnings("ignore")
    lab, fns = setup()
    if sys.argv[1] == "perm":
        run_perm(sys.argv[2], fns[sys.argv[2]], lab)
    elif sys.argv[1] == "lc":
        run_lc(fns["kcl_reading"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
