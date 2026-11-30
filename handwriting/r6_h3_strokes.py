"""
H3: strokes-only as the confound-robust input. (1) Reproduce Round 5 exactly (original and
strokes-only arms, five cohorts) against results_cv/_round5_partial/analysis1.json; abort on
any mismatch. (2) External check: train model A on all HandPD (original / strokes-only), score
deduplicated NewHandPD once, specificity by scan style.
Checkpoints: _round6_partial/h3_<cohort>.json, h3_external.json.
"""
import json
import os
import sys

import numpy as np

import evaluate_cv
from r5_variants import build_variants
from r6_common import (COHORTS, IMAGE_COHORTS, N_BOOT, REPEATS, R5_REFERENCE, VARIANT_ROOT_R5,
                       VARIANT_ROOT_R6, load, load_reps, log, save, save_reps)
from round4 import block, flatten, fuse, fused_A, list_newhandpd, scan_style, sigmoid, subj_logit
from round5 import arm_scores, exact_mcnemar, load_cohort, subject_level

ARMS = ("original", "strokes_only")
GATE_KEYS = ("n", "n_pd", "n_healthy", "confusion", "accuracy", "accuracy_ci", "sensitivity",
             "specificity", "auc", "auc_ci")


def _same(a, b):
    if isinstance(a, dict):
        return all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return all(_same(x, y) for x, y in zip(a, b))
    return abs(float(a) - float(b)) < 1e-9 or (np.isnan(float(a)) and np.isnan(float(b)))


def gate(cohort, arm, blk, ref):
    bad = [k for k in GATE_KEYS if not _same(ref[cohort][arm][k], blk[k])]
    log(f"  [{cohort}/{arm}] acc {blk['accuracy']:.4f} AUC {blk['auc']:.4f} | round-5 acc "
        f"{ref[cohort][arm]['accuracy']:.4f} AUC {ref[cohort][arm]['auc']:.4f} -> {'OK' if not bad else 'MISMATCH ' + str(bad)}")
    if bad:
        sys.exit(f"ABORT: {cohort}/{arm} does not reproduce {R5_REFERENCE} (fields {bad})")
    return {"reproduces_round5": True, "reference": "results_cv/_round5_partial/analysis1.json"}


def cohort_with_variants(name):
    c = load_cohort(name)
    c["name"] = name
    c["variants"], _qc = build_variants(name, c["paths"], VARIANT_ROOT_R5)
    return c


def run_cohort(name, ref):
    if (done := load(f"h3_{name}")) is not None:
        return done
    c = cohort_with_variants(name)
    out, preds = {}, {}
    for arm in ARMS:
        paths = c["paths"] if arm == "original" else c["variants"][arm]
        _X, reps = arm_scores(c, arm, paths)
        save_reps(f"h3_{name}_{arm}", reps)
        sy, sp = subject_level(c, reps)
        preds[arm] = (sp >= 0.5).astype(int)
        out[arm] = block(sy, sp, preds[arm], N_BOOT)
        out[arm]["gate"] = gate(name, arm, out[arm], ref)
    out["strokes_only"]["mcnemar_vs_original"] = exact_mcnemar(preds["strokes_only"] == sy, preds["original"] == sy)
    save(f"h3_{name}", out)
    return out


def run_fusion(ref):
    if (done := load("h3_fusion")) is not None:
        return done
    m, s = load_cohort("meander"), load_cohort("handpd_spiral")
    out, preds = {}, {}
    for arm in ARMS:
        _subs, sy, sp = fused_A(load_reps(f"h3_meander_{arm}"), load_reps(f"h3_handpd_spiral_{arm}"), m, s)
        preds[arm] = (sp >= 0.5).astype(int)
        out[arm] = block(sy, sp, preds[arm], N_BOOT)
        out[arm]["gate"] = gate("fusion", arm, out[arm], ref)
    out["strokes_only"]["mcnemar_vs_original"] = exact_mcnemar(preds["strokes_only"] == sy, preds["original"] == sy)
    save("h3_fusion", out)
    return out


# ---------------------------------------------------------------- external ---

def handpd_train(kind):
    c = cohort_with_variants(kind)
    return c


def external(h1):
    if (done := load("h3_external")) is not None:
        return done
    hp = {"meander": handpd_train("meander"), "spiral": handpd_train("handpd_spiral")}
    ext_paths, audit = list_newhandpd({"meander": hp["meander"]["paths"], "spiral": hp["spiral"]["paths"]})
    ext, qc = {}, {}
    for kind, cohort in (("meander", "meander"), ("spiral", "handpd_spiral")):
        p, y, g = flatten(ext_paths[kind])
        var, q = build_variants(cohort, p, os.path.join(VARIANT_ROOT_R6, "newhandpd"))
        ext[kind] = {"paths": p, "y": y, "g": g, "strokes_only": var["strokes_only"]}
        qc[kind] = {"n_images": len(q), "n_empty": sum(r["empty"] for r in q),
                    "n_over_60pct": sum(r["over_60pct"] for r in q),
                    "mean_coverage": float(np.mean([r["coverage"] for r in q])),
                    "flagged": [r for r in q if r["empty"] or r["over_60pct"]]}
    styles = scan_style(ext["spiral"]["paths"] + ext["meander"]["paths"],
                        np.concatenate([ext["spiral"]["g"], ext["meander"]["g"]]))
    flagged_subjects = sorted(set(h1.get("newhandpd_subjects_near_dup_of_handpd", [])))
    res = {"dedupe_audit": audit, "strokes_mask_qc": qc, "scan_style": styles,
           "h1_flagged_newhandpd_subjects": flagged_subjects}
    for arm in ARMS:
        logits = {}
        for kind, cohort in (("meander", "meander"), ("spiral", "handpd_spiral")):
            tr = hp[kind]
            tr_paths = tr["paths"] if arm == "original" else tr["variants"]["strokes_only"]
            tr_task = cohort if arm == "original" else f"r5_{cohort}_strokes_only"
            te_paths = ext[kind]["paths"] if arm == "original" else ext[kind]["strokes_only"]
            te_task = f"newhandpd_{kind}" if arm == "original" else f"r6_newhandpd_{kind}_strokes_only"
            Xtr, Xte = evaluate_cv.embeddings(tr_task, tr_paths), evaluate_cv.embeddings(te_task, te_paths)
            h = evaluate_cv.head().fit(Xtr, tr["y"])
            logits[kind] = subj_logit(ext[kind]["g"], ext[kind]["y"], h.predict_proba(Xte)[:, 1])
        res[arm] = {}
        for kind in ("meander", "spiral", "fusion"):
            if kind == "fusion":
                subs, prob = fuse(logits["meander"][0], logits["spiral"][0])
                lab = logits["meander"][1]
            else:
                lg, lab = logits[kind]
                subs = sorted(lg)
                prob = sigmoid(np.array([lg[k] for k in subs]))
            res[arm][kind] = score_external(subs, lab, prob, styles, flagged_subjects)
        log(f"  external {arm}: " + ", ".join(f"{k} AUC {res[arm][k]['all']['auc']:.3f}" for k in res[arm]))
    with open(os.path.join(os.path.dirname(R5_REFERENCE), "..", "round4_metrics.json"), encoding="utf-8") as fh:
        r4 = json.load(fh)["analysis3_external"]
    res["original_matches_round4"] = {k: bool(_same({"a": r4[k]["A_baseline_b0"]["accuracy"], "b": r4[k]["A_baseline_b0"]["auc"]},
                                                   {"a": res["original"][k]["all"]["accuracy"], "b": res["original"][k]["all"]["auc"]}))
                                      for k in ("meander", "spiral", "fusion")}
    save("h3_external", res)
    return res


def score_external(subs, lab, prob, styles, flagged):
    sy = np.array([lab[k] for k in subs])
    pred = (prob >= 0.5).astype(int)
    out = {"all": block(sy, prob, pred, N_BOOT)}
    for st in ("handpd_style", "white_paper"):
        idx = [i for i, k in enumerate(subs) if styles[k] == st and sy[i] == 0]
        tn = int(sum(pred[i] == 0 for i in idx))
        from common.metrics import clopper_pearson_ci
        out[f"specificity_{st}"] = {"n_healthy": len(idx), "tn": tn,
                                    "specificity": tn / len(idx) if idx else float("nan"),
                                    "ci": list(clopper_pearson_ci(tn, len(idx)))}
    keep = [i for i, k in enumerate(subs) if k not in set(flagged)]
    if flagged and len(set(sy[keep])) == 2:
        out["excluding_h1_flagged"] = block(sy[keep], prob[keep], pred[keep], N_BOOT)
    out["subject_scores"] = {k: {"label": int(l), "prob": round(float(p), 4), "style": styles[k]}
                             for k, l, p in zip(subs, sy, prob)}
    return out


def main(stage):
    with open(R5_REFERENCE, encoding="utf-8") as fh:
        ref = json.load(fh)
    if stage in ("gate", "all"):
        for name in IMAGE_COHORTS:
            run_cohort(name, ref)
        run_fusion(ref)
        log("H3 reproduction gate passed for all five cohorts")
    if stage in ("external", "all"):
        external(load("h1_phash") or {})
    return {c: load(f"h3_{c}") for c in COHORTS}


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
