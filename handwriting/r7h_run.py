"""
Round 7 PART H7 runner (rules in r7h_common.py). Stages, each checkpointed in results_cv/_round7_partial:
  qc   H7.1 ink mask v2: build strokes-only v2 PNGs, coverage per cohort / scan style, pass or fail.
  h72  H7.2 model A on strokes-only v2, five cohorts + NewHandPD external (only if QC passed).
  h73  H7.3 nested selection among B0 / EfficientNetV2-S / ConvNeXt-T / mean log-odds on strokes-only.
USAGE  python r7h_run.py [qc|h72|h73|all]
"""
import json
import os
import sys

import numpy as np
from PIL import Image

import evaluate_cv
import r6_common as r6
from common import backbones as bb
from ensemble_cv import _folds
from improve_cv import subject_collapse
from r5_variants import build_variants, load_rgb_like_model, patient_ink
from r6_h3_strokes import score_external
from r7h_common import (CANDIDATES, HANDPD_FAMILY, IMAGE_COHORTS, N_BOOT, PARTIAL, QC_HIGH, QC_LOW, REPEATS,
                        VARIANT_ROOT_R7, ink_v2)
from round4 import block, flatten, fuse, fused_A, list_newhandpd, oof_A_per_repeat, scan_style, sigmoid, subj_logit
from round5 import exact_mcnemar, load_cohort, subject_level

N_INNER = 3


# ------------------------------------------------------------- checkpoints ---
def _path(name):
    return os.path.join(PARTIAL, f"{name}.json")


def load(name):
    p = _path(name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def save(name, obj):
    tmp = _path(name) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=r6._default)
    os.replace(tmp, _path(name))


def save_arr(name, **arrs):
    np.savez_compressed(os.path.join(PARTIAL, f"{name}.npz"), **arrs)


def load_arr(name):
    p = os.path.join(PARTIAL, f"{name}.npz")
    return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------- data ---
def strokes_v2(family, paths, subdir):
    """Write strokes-only v2 PNGs once; return their paths and per-image v2 / round-5 coverage."""
    d = os.path.join(VARIANT_ROOT_R7, subdir, "strokes_only_v2")
    os.makedirs(d, exist_ok=True)
    out, cov, cov_r5 = [], [], []
    r5_family = "meander" if "meander" in family else ("handpd_spiral" if family in HANDPD_FAMILY else family)
    for i, p in enumerate(paths):
        rgb = load_rgb_like_model(p)
        ink = ink_v2(rgb, family)
        q = os.path.join(d, f"{i:04d}_{os.path.splitext(os.path.basename(p))[0]}.png")
        if not os.path.exists(q):
            img = np.full_like(rgb, 255)
            img[ink] = 0
            Image.fromarray(img).save(q)
        out.append(q)
        cov.append(float(ink.mean()))
        cov_r5.append(float(patient_ink(rgb, r5_family).mean()))
    return out, np.array(cov), np.array(cov_r5)


def handpd_and_external():
    hp = {"meander": load_cohort("meander"), "spiral": load_cohort("handpd_spiral")}
    ext_paths, audit = list_newhandpd({"meander": hp["meander"]["paths"], "spiral": hp["spiral"]["paths"]})
    ext = {}
    for kind in ("meander", "spiral"):
        p, y, g = flatten(ext_paths[kind])
        ext[kind] = {"paths": p, "y": np.asarray(y), "g": np.asarray(g)}
    styles = scan_style(ext["spiral"]["paths"] + ext["meander"]["paths"],
                        np.concatenate([ext["spiral"]["g"], ext["meander"]["g"]]))
    return hp, ext, styles, audit


def _stats(x):
    x = np.asarray(x)
    return {"n_images": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "min": float(x.min()), "max": float(x.max()), "n_empty": int((x == 0).sum()),
            "n_over_60pct": int((x > 0.60).sum())}


# ------------------------------------------------------------- H7.1 ---
def stage_qc():
    if (done := load("h71_qc")) is not None:
        return done
    res = {"cohorts": {}, "newhandpd": {}}
    for c in IMAGE_COHORTS:
        d = load_cohort(c)
        _p, cov, cov5 = strokes_v2(c, d["paths"], c)
        res["cohorts"][c] = {"v2": _stats(cov), "round5_mask": _stats(cov5)}
        log(f"  QC {c}: v2 mean coverage {cov.mean():.4f} (round-5 mask {cov5.mean():.4f})")
    _hp, ext, styles, _audit = handpd_and_external()
    for kind in ("meander", "spiral"):
        fam = f"newhandpd_{kind}"
        _p, cov, cov5 = strokes_v2(fam, ext[kind]["paths"], fam)
        st = np.array([styles[g] for g in ext[kind]["g"]])
        res["newhandpd"][kind] = {s: {"v2": _stats(cov[st == s]), "round5_mask": _stats(cov5[st == s])}
                                  for s in ("handpd_style", "white_paper")}
    res["checks"] = {}
    for kind, cohort in (("meander", "meander"), ("spiral", "handpd_spiral")):
        ref = res["cohorts"][cohort]["v2"]["mean"]
        wp = res["newhandpd"][kind]["white_paper"]["v2"]["mean"]
        ratio = wp / ref
        res["checks"][kind] = {"handpd_training_mean": ref, "white_paper_mean": wp, "ratio": ratio,
                               "pass": bool(QC_LOW <= ratio <= QC_HIGH)}
        log(f"  QC {kind}: white-paper {wp:.4f} / HandPD {ref:.4f} = {ratio:.2f} -> "
            f"{'PASS' if res['checks'][kind]['pass'] else 'FAIL'}")
    res["pass"] = all(v["pass"] for v in res["checks"].values())
    save("h71_qc", res)
    return res


# ------------------------------------------------------------- H7.2 ---
def v2_paths(cohort):
    return [os.path.join(VARIANT_ROOT_R7, cohort, "strokes_only_v2", f"{i:04d}_{os.path.splitext(os.path.basename(p))[0]}.png")
            for i, p in enumerate(load_cohort(cohort)["paths"])]


def stage_h72(qc):
    if not qc["pass"]:
        res = {"stopped": True, "reason": "ink mask v2 failed QC (see h71_qc); H7.2 not run, as pre-stated"}
        save("h72", res)
        return res
    if (done := load("h72")) is not None:
        return done
    res = {"stopped": False}
    reps_v2 = {}
    for c in IMAGE_COHORTS:
        d = load_cohort(c)
        X = evaluate_cv.embeddings(f"r7_{c}_strokes_v2", v2_paths(c))
        reps_v2[c] = oof_A_per_repeat(X, d["y"], d["g"], REPEATS)
        save_arr(f"h72_{c}_reps", reps=np.asarray(reps_v2[c]))
        res[c] = arms_block(d, reps_v2[c], r6.load_reps(f"h3_{c}_original"), r6.load_reps(f"h3_{c}_strokes_only"))
        log(f"  H7.2 {c}: strokes-only v2 AUC {res[c]['strokes_only_v2']['auc']:.3f} "
            f"(original {res[c]['original']['auc']:.3f})")
    m, s = load_cohort("meander"), load_cohort("handpd_spiral")
    fus = {}
    for arm, rm, rs in (("original", r6.load_reps("h3_meander_original"), r6.load_reps("h3_handpd_spiral_original")),
                        ("strokes_only_round5", r6.load_reps("h3_meander_strokes_only"),
                         r6.load_reps("h3_handpd_spiral_strokes_only")),
                        ("strokes_only_v2", reps_v2["meander"], reps_v2["handpd_spiral"])):
        _subs, sy, sp = fused_A(rm, rs, m, s)
        fus[arm] = (sy, sp)
    res["fusion"] = blocks_with_mcnemar(fus)
    res["external"] = external_v2()
    save("h72", res)
    return res


def arms_block(d, reps_v2, reps_orig, reps_r5):
    arms = {}
    for arm, reps in (("original", reps_orig), ("strokes_only_round5", reps_r5), ("strokes_only_v2", reps_v2)):
        arms[arm] = subject_level(d, reps)
    return blocks_with_mcnemar(arms)


def blocks_with_mcnemar(arms):
    out = {}
    sy0, sp0 = arms["original"]
    for arm, (sy, sp) in arms.items():
        pred = (sp >= 0.5).astype(int)
        out[arm] = block(sy, sp, pred, N_BOOT)
        if arm != "original":
            out[arm]["mcnemar_vs_original"] = exact_mcnemar(pred == sy, (sp0 >= 0.5).astype(int) == sy0)
    return out


def external_v2():
    hp, ext, styles, audit = handpd_and_external()
    flagged = sorted(set((r6.load("h1_phash") or {}).get("newhandpd_subjects_near_dup_of_handpd", [])))
    logits = {}
    for kind, cohort in (("meander", "meander"), ("spiral", "handpd_spiral")):
        Xtr = evaluate_cv.embeddings(f"r7_{cohort}_strokes_v2", v2_paths(cohort))
        fam = f"newhandpd_{kind}"
        te_paths = [os.path.join(VARIANT_ROOT_R7, fam, "strokes_only_v2",
                                 f"{i:04d}_{os.path.splitext(os.path.basename(p))[0]}.png")
                    for i, p in enumerate(ext[kind]["paths"])]
        Xte = evaluate_cv.embeddings(f"r7_newhandpd_{kind}_strokes_v2", te_paths)
        h = evaluate_cv.head().fit(Xtr, hp[kind]["y"])
        logits[kind] = subj_logit(ext[kind]["g"], ext[kind]["y"], h.predict_proba(Xte)[:, 1])
    out = {"dedupe_audit": audit, "scan_style": styles}
    for kind in ("meander", "spiral", "fusion"):
        if kind == "fusion":
            subs, prob = fuse(logits["meander"][0], logits["spiral"][0])
            lab = logits["meander"][1]
        else:
            lg, lab = logits[kind]
            subs = sorted(lg)
            prob = sigmoid(np.array([lg[k] for k in subs]))
        out[kind] = score_external(subs, lab, prob, styles, flagged)
        log(f"  H7.2 external {kind}: strokes-only v2 AUC {out[kind]['all']['auc']:.3f}")
    out["round6_external_reference"] = "results_cv/_round6_partial/h3_external.json (original and round-5 strokes-only)"
    return out


# ------------------------------------------------------------- H7.3 ---
def candidate_features(cohort, paths, tag):
    return {"effnetv2b0": evaluate_cv.embeddings(f"r7_{cohort}_{tag}", paths) if tag == "strokes_v2"
            else evaluate_cv.embeddings(f"r5_{cohort}_strokes_only", paths),
            "effnetv2s": bb.extract(f"r7_{cohort}_{tag}", paths, "effnetv2s", "raw", views=("id",))[0],
            "convnext_t": bb.extract(f"r7_{cohort}_{tag}", paths, "convnext_t", "raw", views=("id",))[0]}


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def candidate_probs(feats, y, fit_idx, pred_idx):
    out = {}
    for b in CANDIDATES[:3]:
        h = evaluate_cv.head().fit(feats[b][fit_idx], y[fit_idx])
        out[b] = h.predict_proba(feats[b][pred_idx])[:, 1]
    out["mean_logodds"] = sigmoid(np.mean([_logit(out[b]) for b in CANDIDATES[:3]], axis=0))
    return out


def subject_bal_acc(g, y, p):
    from sklearn.metrics import balanced_accuracy_score
    _s, sy, sp = subject_collapse(g, y, p)
    return float(balanced_accuracy_score(sy, (sp >= 0.5).astype(int)))


def select_cohort(cohort, paths, tag):
    if (done := load(f"h73_{cohort}")) is not None:
        return done
    from sklearn.model_selection import GroupKFold
    d = load_cohort(cohort)
    y, g = d["y"], d["g"]
    feats = candidate_features(cohort, paths, tag)
    reps = {k: [] for k in CANDIDATES + ("selected",)}
    log_sel = []
    for r in range(REPEATS):
        probs = {k: np.zeros(len(y)) for k in reps}
        for k, (tr, te) in enumerate(_folds(y, g, r)):
            inner = {c: np.zeros(len(tr)) for c in CANDIDATES}
            for a, b in GroupKFold(n_splits=N_INNER).split(tr, y[tr], g[tr]):
                assert set(g[tr][a]).isdisjoint(set(g[tr][b])), "inner person leak"
                for c, p in candidate_probs(feats, y, tr[a], tr[b]).items():
                    inner[c][b] = p
            scores = [subject_bal_acc(g[tr], y[tr], inner[c]) for c in CANDIDATES]
            sel = CANDIDATES[int(np.argmax(scores))]
            outer = candidate_probs(feats, y, tr, te)
            for c in CANDIDATES:
                probs[c][te] = outer[c]
            probs["selected"][te] = outer[sel]
            log_sel.append({"repeat": r, "fold": k, "inner_bal_acc": dict(zip(CANDIDATES, scores)), "selected": sel})
        for c in reps:
            reps[c].append(probs[c])
    save_arr(f"h73_{cohort}_reps", **{c: np.asarray(v) for c, v in reps.items()})
    res = {"input": tag, "selection_log": log_sel,
           "selected_counts": {c: sum(e["selected"] == c for e in log_sel) for c in CANDIDATES}}
    sy, sp_sel = subject_level(d, reps["selected"])
    res["selected"] = block(sy, sp_sel, (sp_sel >= 0.5).astype(int), N_BOOT)
    pred_sel = (sp_sel >= 0.5).astype(int)
    for c in CANDIDATES:
        _sy, sp = subject_level(d, reps[c])
        res[c] = block(sy, sp, (sp >= 0.5).astype(int), N_BOOT)
        res[c]["note"] = "not a selection-free estimate"
    _sy, sp_b0 = subject_level(d, reps["effnetv2b0"])
    res["selected"]["mcnemar_vs_b0_candidate"] = exact_mcnemar(pred_sel == sy, (sp_b0 >= 0.5).astype(int) == sy)
    save(f"h73_{cohort}", res)
    log(f"  H7.3 {cohort}: selected AUC {res['selected']['auc']:.3f} acc {res['selected']['accuracy']:.3f}; "
        f"picks {res['selected_counts']}")
    return res


def stage_h73(qc):
    tag = "strokes_v2" if qc["pass"] else "strokes_r5"
    out = {}
    for c in IMAGE_COHORTS:
        if tag == "strokes_v2":
            paths = v2_paths(c)
        else:
            paths, _qc = build_variants(c, load_cohort(c)["paths"], r6.VARIANT_ROOT_R5)
            paths = paths["strokes_only"]
        out[c] = select_cohort(c, paths, tag)
        bb.free()
    if (done := load("h73_fusion")) is None:
        m, s = load_cohort("meander"), load_cohort("handpd_spiral")
        rm, rs = load_arr("h73_meander_reps"), load_arr("h73_handpd_spiral_reps")
        done = {}
        for c in ("selected",) + CANDIDATES:
            _subs, sy, sp = fused_A(list(rm[c]), list(rs[c]), m, s)
            done[c] = block(sy, sp, (sp >= 0.5).astype(int), N_BOOT)
            if c != "selected":
                done[c]["note"] = "not a selection-free estimate"
        save("h73_fusion", done)
    out["fusion"] = done
    return out


def main(stage):
    qc = stage_qc()
    log(f"H7.1 QC {'PASSED' if qc['pass'] else 'FAILED'}")
    if stage in ("h72", "all"):
        stage_h72(qc)
    if stage in ("h73", "all"):
        stage_h73(qc)
    log("H7 done")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
