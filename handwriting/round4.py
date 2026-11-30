"""
Round 4: HandPD spirals, subject-level meander+spiral fusion, and NewHandPD as
an external test set. Implements CLAUDE_CODE_PROMPT_ROUND4.md, which was fixed
before any new data was scored.

MODELS (unchanged code, imported, not reimplemented)
  A  baseline_b0          evaluate_cv.embeddings + evaluate_cv.head, threshold 0.5
  B  ens_backbone_tuned   7 frozen backbones, raw, TTA, log-odds averaged,
                          Youden threshold fitted on inner training folds

ANALYSES
  1  HandPD spiral alone: StratifiedGroupKFold(5) x 3, models A and B.
  2  HandPD fusion: per subject, mean of meander and spiral log-odds, both
     out-of-fold from the SAME outer folds (asserted subject by subject).
  3  External: train on all 92 HandPD subjects, score deduplicated NewHandPD
     once (meander, spiral, fusion).

DEVIATION FROM THE WRITTEN PLAN (decided after the data audit, BEFORE scoring,
approved by the user): NewHandPD turned out to contain byte-identical copies of
HandPD subjects. The plan's own SHA-1 dedupe rule, applied across HandPD and
NewHandPD together, removes them, leaving only the subjects that are not in
the training data. Specificity on that remainder is additionally split by scan
style (blue-tinted HandPD-style paper vs white paper), a split defined from the
images' colour alone before any model was scored on them.

USAGE
  py -3.11 round4.py
"""
import argparse
import json
import os
import re
import time

import numpy as np

import config
import evaluate_cv
from common import backbones as bb
from common.dataio import dedupe, list_folder, list_meander
from common.metrics import bootstrap_auc_ci, clopper_pearson_ci, mcnemar
from ensemble_cv import _folds, _head, _logit, _pick_threshold, run_members_tuned
from improve_cv import (BACKBONE_LIST, N_OUTER, OUT_DIR, SEED, FeatureBank,
                        plain_oof, subject_collapse)

RAW = os.path.join(config.DATA_DIR, "round4_raw")
HANDPD_SPIRAL = os.path.join(RAW, "Spiral_HandPD")
NEW = {
    ("meander", 0): os.path.join(RAW, "HealthyMeander", "HealthyMeander"),
    ("meander", 1): os.path.join(RAW, "PatientMeander", "PatientMeander"),
    ("spiral", 0): os.path.join(RAW, "HealthySpiral", "HealthySpiral"),
    ("spiral", 1): os.path.join(RAW, "PatientSpiral", "PatientSpiral"),
}
N_INNER = 4
STYLE_BG_TINT_CUT = 10.0     # mean background (B - R); HandPD-style ~20, white ~2
SUMMARY = os.path.join(OUT_DIR, "round4_summary.txt")
METRICS = os.path.join(OUT_DIR, "round4_metrics.json")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ data ---

def list_handpd_spiral():
    paths, y = [], []
    for label, sub in [(0, "SpiralControl"), (1, "SpiralPatients")]:
        p, lab = list_folder(os.path.join(HANDPD_SPIRAL, sub), label)
        paths += p
        y += lab
    paths, y = dedupe(paths, y)
    groups = np.array([os.path.basename(p).split("-")[0] for p in paths])
    return paths, np.asarray(y), groups


def check_handpd_pairing(ym, gm, ys, gs):
    """Plan: assert subject IDs and labels agree between meander and spiral."""
    lab_m = {g: int(l) for g, l in zip(gm, ym)}
    lab_s = {g: int(l) for g, l in zip(gs, ys)}
    assert set(lab_m) == set(lab_s), (
        f"subject sets differ: only meander {sorted(set(lab_m) - set(lab_s))}, "
        f"only spiral {sorted(set(lab_s) - set(lab_m))}")
    bad = [g for g in lab_m if lab_m[g] != lab_s[g]]
    assert not bad, f"label disagreement between meander and spiral: {bad}"
    for g in lab_m:
        assert len(set(ym[gm == g])) == 1 and len(set(ys[gs == g])) == 1
    return len(lab_m), sum(v == 0 for v in lab_m.values())


def new_subject(fname):
    m = re.match(r"^(?:sp|mea)\d-([HP])(\d+)\.", fname)
    assert m, f"unparsed NewHandPD file {fname}"
    return f"{m.group(1)}{int(m.group(2))}"


def list_newhandpd(handpd_paths):
    """NewHandPD after SHA-1 dedupe against HandPD (HandPD listed first, so the
    HandPD copy is the one kept) and against itself."""
    out, audit = {}, {}
    for kind in ("meander", "spiral"):
        hp = list(handpd_paths[kind])
        new_p, new_y = [], []
        for label in (0, 1):
            p, lab = list_folder(NEW[(kind, label)], label)
            new_p += p
            new_y += lab
        kept, _ = dedupe(hp + new_p, [-1] * len(hp) + new_y, by_name=True, verbose=False)
        kept_new = set(kept[len(hp):]) if kept[:len(hp)] == hp else None
        assert kept_new is not None, "HandPD images were dropped during dedupe"
        subj_all, subj_kept = {}, {}
        for p, l in zip(new_p, new_y):
            s = new_subject(os.path.basename(p))
            subj_all.setdefault(s, []).append(p)
            if p in kept_new:
                subj_kept.setdefault(s, []).append(p)
        partial = [s for s in subj_kept if len(subj_kept[s]) != len(subj_all[s])]
        assert not partial, f"{kind}: subjects only partly duplicated: {partial}"
        audit[kind] = {"subjects_in_download": len(subj_all),
                       "subjects_removed_as_duplicates": len(subj_all) - len(subj_kept),
                       "subjects_kept": len(subj_kept),
                       "images_in_download": len(new_p)}
        out[kind] = subj_kept
    assert set(out["meander"]) == set(out["spiral"]), "meander/spiral survivors differ"
    return out, audit


def flatten(subj_paths):
    subs = sorted(subj_paths, key=lambda s: (s[0], int(s[1:])))
    paths = [p for s in subs for p in subj_paths[s]]
    groups = np.array([s for s in subs for _ in subj_paths[s]])
    y = np.array([0 if s[0] == "H" else 1 for s in groups])
    return paths, y, groups


def scan_style(paths, groups):
    """Mean background blue-minus-red per subject: label-free, image-only."""
    from PIL import Image

    tint = {}
    for p, g in zip(paths, groups):
        a = np.asarray(Image.open(p).convert("RGB").resize((200, 200)), dtype=float)
        bg = a[a.mean(-1) > 150]
        tint.setdefault(g, []).append(bg[:, 2].mean() - bg[:, 0].mean())
    return {g: ("handpd_style" if np.mean(v) >= STYLE_BG_TINT_CUT else "white_paper")
            for g, v in tint.items()}


# -------------------------------------------------------------- features ---

def ensemble_mats(task, paths):
    """The 7 member matrices of ens_backbone, exactly as ensemble_cv builds them."""
    for b in BACKBONE_LIST:
        t0 = time.time()
        bb.extract(task, paths, b, "raw", verbose=False)
        print(f"    {task}/{b}: ready ({time.time() - t0:.0f}s)", flush=True)
        bb.free(b)
    bank = FeatureBank(task, paths)
    return [bank.matrix((b, "raw", True)) for b in BACKBONE_LIST]


# ------------------------------------------------- per-repeat OOF scores ---

def oof_A_per_repeat(X, y, groups, repeats):
    """Model A, keeping each repeat's OOF probabilities (needed for fusion).
    Same folds and head as improve_cv.plain_oof; equality asserted by caller."""
    out = []
    for r in range(repeats):
        probs = np.zeros(len(y))
        for tr, te in _folds(y, groups, r):
            m = evaluate_cv.head()
            m.fit(X[tr], y[tr])
            probs[te] = m.predict_proba(X[te])[:, 1]
        out.append(probs)
    return out


def ens_prob(mats, y, fit_idx, pred_idx):
    acc = np.zeros(len(pred_idx))
    for X in mats:
        m = _head()
        m.fit(X[fit_idx], y[fit_idx])
        acc += _logit(m.predict_proba(X[pred_idx])[:, 1])
    return sigmoid(acc / len(mats))


def inner_folds(y, groups, tr, r):
    from sklearn.model_selection import StratifiedGroupKFold

    inner = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED + 1000 * r)
    folds = []
    for itr, ite in inner.split(np.zeros((len(tr), 1)), y[tr], groups[tr]):
        assert set(groups[tr][itr]).isdisjoint(set(groups[tr][ite]))
        folds.append((itr, ite))
    return folds


def same_subject_folds(fa, ga, fb, gb):
    """True when two fold lists hold out exactly the same subjects, in order."""
    if len(fa) != len(fb):
        return False
    return all(set(ga[a[1]]) == set(gb[b[1]]) and set(ga[a[0]]) == set(gb[b[0]])
               for a, b in zip(fa, fb))


# ---------------------------------------------------------------- fusion ---

def subj_logit(groups, y, prob):
    subs, sy, sp = subject_collapse(groups, y, prob)
    return dict(zip(subs, _logit(sp))), dict(zip(subs, sy))


def fuse(dm, ds):
    subs = sorted(dm)
    assert set(dm) == set(ds)
    return subs, sigmoid(np.array([(dm[s] + ds[s]) / 2.0 for s in subs]))


def fused_A(pm_reps, ps_reps, m, s):
    """Per repeat: subject log-odds averaged across modalities; then averaged
    over repeats as probabilities, exactly like the single-modality arms."""
    total = None
    for pm, ps in zip(pm_reps, ps_reps):
        lm, ly = subj_logit(m["g"], m["y"], pm)
        ls, _ = subj_logit(s["g"], s["y"], ps)
        subs, fp = fuse(lm, ls)
        total = fp if total is None else total + fp
    sy = np.array([ly[k] for k in subs])
    return subs, sy, total / len(pm_reps)


def fused_B(m, s, repeats):
    """Model B on the fused score. The Youden threshold is fitted on the FUSED
    inner-fold OOF subject scores, so it is nested exactly like model B."""
    subs_all = sorted(set(m["g"]))
    idx = {k: i for i, k in enumerate(subs_all)}
    prob_sum, vote_sum, thrs = np.zeros(len(subs_all)), np.zeros(len(subs_all)), []
    for r in range(repeats):
        fm, fs = _folds(m["y"], m["g"], r), _folds(s["y"], s["g"], r)
        assert same_subject_folds(fm, m["g"], fs, s["g"]), "outer folds differ"
        for (trm, tem), (trs, tes) in zip(fm, fs):
            thr = _fused_inner_threshold(m, s, trm, trs, r)
            thrs.append(thr)
            lm, _ = subj_logit(m["g"][tem], m["y"][tem], ens_prob(m["mats"], m["y"], trm, tem))
            ls, _ = subj_logit(s["g"][tes], s["y"][tes], ens_prob(s["mats"], s["y"], trs, tes))
            subs, fp = fuse(lm, ls)
            for k, p in zip(subs, fp):
                prob_sum[idx[k]] += p
                vote_sum[idx[k]] += float(p >= thr)
    lab = dict(zip(m["g"], m["y"]))
    sy = np.array([int(lab[k]) for k in subs_all])
    return subs_all, sy, prob_sum / repeats, (vote_sum / repeats >= 0.5).astype(int), thrs


def _fused_inner_threshold(m, s, trm, trs, r):
    im, is_ = inner_folds(m["y"], m["g"], trm, r), inner_folds(s["y"], s["g"], trs, r)
    assert same_subject_folds(im, m["g"][trm], is_, s["g"][trs]), "inner folds differ"
    lm_all, ls_all, lab = {}, {}, {}
    for (a_tr, a_te), (b_tr, b_te) in zip(im, is_):
        pm = ens_prob(m["mats"], m["y"], trm[a_tr], trm[a_te])
        ps = ens_prob(s["mats"], s["y"], trs[b_tr], trs[b_te])
        lm, ly = subj_logit(m["g"][trm[a_te]], m["y"][trm[a_te]], pm)
        ls, _ = subj_logit(s["g"][trs[b_te]], s["y"][trs[b_te]], ps)
        lm_all.update(lm); ls_all.update(ls); lab.update(ly)
    subs, fp = fuse(lm_all, ls_all)
    return _pick_threshold(np.array([lab[k] for k in subs]), fp, "balanced")


# --------------------------------------------------------------- scoring ---

def block(sy, prob, pred, n_boot):
    sy, pred = np.asarray(sy), np.asarray(pred)
    tp = int(((pred == 1) & (sy == 1)).sum()); fn = int(((pred == 0) & (sy == 1)).sum())
    tn = int(((pred == 0) & (sy == 0)).sum()); fp = int(((pred == 1) & (sy == 0)).sum())
    n, k = len(sy), tp + tn
    if len(set(sy.tolist())) == 2:
        auc, lo, hi = bootstrap_auc_ci(sy, prob, n_boot=n_boot)
    else:
        auc, lo, hi = float("nan"), float("nan"), float("nan")
    floor = max((sy == 1).mean(), (sy == 0).mean())
    return {
        "n": n, "n_pd": int((sy == 1).sum()), "n_healthy": int((sy == 0).sum()),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": k / n, "accuracy_ci": list(clopper_pearson_ci(k, n)),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "sensitivity_ci": list(clopper_pearson_ci(tp, tp + fn)),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "specificity_ci": list(clopper_pearson_ci(tn, tn + fp)),
        "auc": auc, "auc_ci": [lo, hi], "majority_floor": float(floor),
    }


def compare(res, sy, pred_a, pred_b):
    mc = mcnemar(np.asarray(pred_b) == sy, np.asarray(pred_a) == sy)
    res["mcnemar_B_vs_A"] = mc
    return res


# -------------------------------------------------------- analyses 1 & 2 ---

def single_modality(name, Xa, mats, y, g, repeats, n_boot):
    """Model A via unchanged plain_oof, model B via unchanged run_members_tuned."""
    pa, rep_a = plain_oof(Xa, y, g, repeats, evaluate_cv.head)
    _s, sy, spa = subject_collapse(g, y, pa)
    pb, vb, thrs = run_members_tuned(mats, y, g, repeats, objective="balanced")
    _s, _sy, spb = subject_collapse(g, y, pb)
    _s, _sy, svb = subject_collapse(g, y, vb)
    pred_a, pred_b = (spa >= 0.5).astype(int), (svb >= 0.5).astype(int)
    res = {"A_baseline_b0": block(sy, spa, pred_a, n_boot),
           "B_ens_backbone_tuned": block(sy, spb, pred_b, n_boot)}
    res["A_baseline_b0"]["per_repeat_subject_auc"] = [round(v, 4) for v in rep_a]
    res["B_ens_backbone_tuned"]["fitted_thresholds"] = [round(t, 4) for t in thrs]
    print(f"  [{name}] A acc {res['A_baseline_b0']['accuracy']:.3f} AUC {res['A_baseline_b0']['auc']:.3f} | "
          f"B acc {res['B_ens_backbone_tuned']['accuracy']:.3f} AUC {res['B_ens_backbone_tuned']['auc']:.3f}",
          flush=True)
    return compare(res, sy, pred_a, pred_b), pa


def fusion_cv(m, s, pa_m_avg, pa_s_avg, repeats, n_boot):
    reps_m = oof_A_per_repeat(m["Xa"], m["y"], m["g"], repeats)
    reps_s = oof_A_per_repeat(s["Xa"], s["y"], s["g"], repeats)
    assert np.allclose(np.mean(reps_m, 0), pa_m_avg), "per-repeat A != plain_oof (meander)"
    assert np.allclose(np.mean(reps_s, 0), pa_s_avg), "per-repeat A != plain_oof (spiral)"
    subs, sy, fa = fused_A(reps_m, reps_s, m, s)
    pred_a = (fa >= 0.5).astype(int)
    subs_b, sy_b, fb, pred_b, thrs = fused_B(m, s, repeats)
    assert subs == subs_b and np.array_equal(sy, sy_b)
    res = {"A_baseline_b0": block(sy, fa, pred_a, n_boot),
           "B_ens_backbone_tuned": block(sy, fb, pred_b, n_boot)}
    res["B_ens_backbone_tuned"]["fitted_thresholds"] = [round(t, 4) for t in thrs]
    print(f"  [fusion] A acc {res['A_baseline_b0']['accuracy']:.3f} AUC {res['A_baseline_b0']['auc']:.3f} | "
          f"B acc {res['B_ens_backbone_tuned']['accuracy']:.3f} AUC {res['B_ens_backbone_tuned']['auc']:.3f}",
          flush=True)
    return compare(res, sy, pred_a, pred_b)


# ------------------------------------------------------------ analysis 3 ---

def full_fit_threshold(d, repeats):
    """Youden thresholds from inner grouped CV over ALL HandPD subjects, one per
    repeat seed, exactly as model B fits them inside an outer training fold."""
    all_idx = np.arange(len(d["y"]))
    thrs = []
    for r in range(repeats):
        oof = np.zeros(len(all_idx))
        for itr, ite in inner_folds(d["y"], d["g"], all_idx, r):
            oof[ite] = ens_prob(d["mats"], d["y"], itr, ite)
        _s, isy, isp = subject_collapse(d["g"], d["y"], oof)
        thrs.append(_pick_threshold(isy, isp, "balanced"))
    return thrs


def fused_full_thresholds(m, s, repeats):
    am, as_ = np.arange(len(m["y"])), np.arange(len(s["y"]))
    return [_fused_inner_threshold(m, s, am, as_, r) for r in range(repeats)]


def external_scores(train, test):
    """Fit on all HandPD, score the external subjects. Returns subject dicts."""
    ma = evaluate_cv.head()
    ma.fit(train["Xa"], train["y"])
    pa = ma.predict_proba(test["Xa"])[:, 1]
    pb = ens_prob_ext(train["mats"], train["y"], test["mats"])
    la, ly = subj_logit(test["g"], test["y"], pa)
    lb, _ = subj_logit(test["g"], test["y"], pb)
    return la, lb, ly


def ens_prob_ext(train_mats, y, test_mats):
    acc = np.zeros(len(test_mats[0]))
    for Xtr, Xte in zip(train_mats, test_mats):
        m = _head()
        m.fit(Xtr, y)
        acc += _logit(m.predict_proba(Xte)[:, 1])
    return sigmoid(acc / len(train_mats))


def external(hp, ext, styles, repeats, n_boot):
    thr = {k: full_fit_threshold(hp[k], repeats) for k in ("meander", "spiral")}
    thr["fusion"] = fused_full_thresholds(hp["meander"], hp["spiral"], repeats)
    sc = {k: external_scores(hp[k], ext[k]) for k in ("meander", "spiral")}
    out = {"thresholds_B": {k: [round(t, 4) for t in v] for k, v in thr.items()}}
    for kind in ("meander", "spiral", "fusion"):
        if kind == "fusion":
            subs, pa = fuse(sc["meander"][0], sc["spiral"][0])
            _s, pb = fuse(sc["meander"][1], sc["spiral"][1])
            lab = sc["meander"][2]
        else:
            la, lb, lab = sc[kind]
            subs = sorted(la)
            pa, pb = sigmoid(np.array([la[k] for k in subs])), sigmoid(np.array([lb[k] for k in subs]))
        sy = np.array([lab[k] for k in subs])
        pred_a = (pa >= 0.5).astype(int)
        votes = np.mean([(pb >= t).astype(float) for t in thr[kind]], axis=0)
        pred_b = (votes >= 0.5).astype(int)
        res = {"A_baseline_b0": block(sy, pa, pred_a, n_boot),
               "B_ens_backbone_tuned": block(sy, pb, pred_b, n_boot)}
        res["by_scan_style_healthy"] = style_split(subs, sy, pred_a, pred_b, styles)
        res["subject_scores"] = {k: {"label": int(l), "A_prob": round(float(a), 4),
                                     "B_prob": round(float(b), 4), "style": styles[k]}
                                 for k, l, a, b in zip(subs, sy, pa, pb)}
        out[kind] = compare(res, sy, pred_a, pred_b)
    return out


def style_split(subs, sy, pred_a, pred_b, styles):
    out = {}
    for st in ("handpd_style", "white_paper"):
        idx = [i for i, k in enumerate(subs) if styles[k] == st and sy[i] == 0]
        n = len(idx)
        for name, pred in (("A", pred_a), ("B", pred_b)):
            tn = int(sum(pred[i] == 0 for i in idx))
            out[f"{st}_{name}"] = {"n_healthy": n, "tn": tn,
                                   "specificity": tn / n if n else float("nan"),
                                   "specificity_ci": list(clopper_pearson_ci(tn, n))}
    return out


# ------------------------------------------------------------------ main ---

def library_versions():
    """Fold assignment depends on the sklearn version (StratifiedGroupKFold's
    shuffle differs between 1.7 and 1.8), so it is recorded with every run."""
    import platform

    import scipy
    import sklearn
    import tensorflow as tf
    import torch

    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "torch": torch.__version__, "tensorflow": tf.__version__}


def device_report():
    import torch

    dev = bb.torch_device()
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    try:
        import tensorflow as tf
        tf_gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    except Exception as e:  # report, do not hide
        tf_gpus = [f"tensorflow import failed: {e}"]
    info = {"torch_device": str(dev), "torch_device_name": name,
            "torch_backbones": [b for b in BACKBONE_LIST if bb.BACKBONES[b] != "keras"],
            "keras_backbones": [b for b in BACKBONE_LIST if bb.BACKBONES[b] == "keras"],
            "tensorflow_gpus": tf_gpus, "versions": library_versions()}
    print(f"  torch backbones on {dev} ({name}); keras backbones on "
          f"{'GPU' if tf_gpus else 'CPU (TensorFlow sees no GPU on native Windows)'}",
          flush=True)
    return info


def load_handpd():
    pm, ym, gm = list_meander(config.MEANDER_ROOT)
    ps, ys, gs = list_handpd_spiral()
    ym, ys = np.asarray(ym), np.asarray(ys)
    n, n_h = check_handpd_pairing(ym, gm, ys, gs)
    print(f"  HandPD pairing OK: {n} subjects ({n_h} healthy / {n - n_h} PD), "
          f"{len(pm)} meander + {len(ps)} spiral images", flush=True)
    for r in range(3):
        assert same_subject_folds(_folds(ym, gm, r), gm, _folds(ys, gs, r), gs), \
            f"repeat {r}: meander and spiral outer folds hold out different subjects"
    return ({"paths": pm, "y": ym, "g": gm}, {"paths": ps, "y": ys, "g": gs})


def add_features(d, task):
    d["Xa"] = evaluate_cv.embeddings(task, d["paths"])
    d["mats"] = ensemble_mats(task, d["paths"])


def meander_sanity(res_m):
    """The re-run meander arms must reproduce results_cv/ensemble_meander.json."""
    with open(os.path.join(OUT_DIR, "ensemble_meander.json"), encoding="utf-8") as fh:
        old = json.load(fh)
    pairs = (("A_baseline_b0", "baseline_b0"), ("B_ens_backbone_tuned", "ens_backbone_tuned"))
    out = {}
    for new, prev in pairs:
        out[new] = {"auc_now": res_m[new]["auc"], "auc_round3": old[prev]["auc"],
                    "acc_now": res_m[new]["accuracy"], "acc_round3": old[prev]["accuracy"]}
        out[new]["match"] = bool(abs(out[new]["auc_now"] - out[new]["auc_round3"]) < 1e-6
                                 and abs(out[new]["acc_now"] - out[new]["acc_round3"]) < 1e-9)
    print(f"  meander reproduces round 3: {all(v['match'] for v in out.values())}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    for f in (SUMMARY, METRICS):
        assert not os.path.exists(f), f"{f} exists; refusing to overwrite earlier results"
    np.random.seed(SEED)
    t0 = time.time()
    res = {"plan": "CLAUDE_CODE_PROMPT_ROUND4.md", "devices": device_report()}

    m, s = load_handpd()
    print("  features: HandPD meander / spiral", flush=True)
    add_features(m, "meander")
    add_features(s, "handpd_spiral")

    print("ANALYSIS 1", flush=True)
    res["analysis1_spiral"], pa_s = single_modality("spiral", s["Xa"], s["mats"], s["y"], s["g"],
                                                    args.repeats, args.n_boot)
    res["reference_meander"], pa_m = single_modality("meander", m["Xa"], m["mats"], m["y"], m["g"],
                                                     args.repeats, args.n_boot)
    res["reference_meander"]["reproduces_round3"] = meander_sanity(res["reference_meander"])

    print("ANALYSIS 2", flush=True)
    res["analysis2_fusion"] = fusion_cv(m, s, pa_m, pa_s, args.repeats, args.n_boot)

    print("ANALYSIS 3", flush=True)
    ext_paths, audit = list_newhandpd({"meander": m["paths"], "spiral": s["paths"]})
    res["newhandpd_dedupe"] = audit
    ext = {}
    for kind in ("meander", "spiral"):
        p, y, g = flatten(ext_paths[kind])
        ext[kind] = {"paths": p, "y": y, "g": g}
        add_features(ext[kind], f"newhandpd_{kind}")
    styles = scan_style(ext["spiral"]["paths"] + ext["meander"]["paths"],
                        np.concatenate([ext["spiral"]["g"], ext["meander"]["g"]]))
    res["newhandpd_scan_style"] = styles
    res["analysis3_external"] = external({"meander": m, "spiral": s}, ext, styles,
                                         args.repeats, args.n_boot)
    res["runtime_min"] = round((time.time() - t0) / 60, 1)

    with open(METRICS, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)
    import round4_report
    text = round4_report.render(res)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"written {SUMMARY} and {METRICS} ({res['runtime_min']} min)")


if __name__ == "__main__":
    main()
