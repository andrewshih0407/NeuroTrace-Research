"""
Round 5: does model A use the pen strokes? Implements CLAUDE_CODE_PROMPT_ROUND5.md,
fixed before any round-5 analysis was run.

Model A only (frozen EfficientNetV2-B0 + logistic C=1, balanced, threshold 0.5),
round-4 protocol: StratifiedGroupKFold(5) x 3 repeats, seeds 42..44, sklearn 1.8.0.

Cohorts: HandPD meander, HandPD spiral, HandPD meander+spiral fusion, Zham spiral,
Zham wave. Definitions of masks/variants: r5_variants.py. Attribution and
deletion: r5_attribution.py. Interpretation rules: round5_report.py.

The ORIGINAL arm must reproduce earlier results exactly or the run aborts:
HandPD cohorts against results_cv/round4_metrics.json, Zham cohorts against
results_cv/ensemble_{spiral,wave}.json (round 3; round 4 did not include them).

USAGE
  <python with scikit-learn 1.8.0> round5.py
"""
import json
import os
import time

import numpy as np

import config
import evaluate_cv
import r5_attribution as ra
from common.dataio import list_meander
from improve_cv import OUT_DIR, SEED, load_task, subject_collapse
from r5_variants import VARIANTS, build_variants
from round4 import block, fused_A, list_handpd_spiral, oof_A_per_repeat

REPEATS = 3
N_BOOT = 2000
VARIANT_ROOT = os.path.join(config.DATA_DIR, "round5_variants")
PARTIAL = os.path.join(OUT_DIR, "_round5_partial")
SUMMARY = os.path.join(OUT_DIR, "round5_summary.txt")
METRICS = os.path.join(OUT_DIR, "round5_metrics.json")
IMAGE_COHORTS = ("meander", "handpd_spiral", "spiral", "wave")
ARMS = ("original",) + VARIANTS


def log(msg):
    print(msg, flush=True)


def load_cohort(c):
    if c == "meander":
        p, y, g = list_meander(config.MEANDER_ROOT)
    elif c == "handpd_spiral":
        p, y, g = list_handpd_spiral()
    else:
        p, y, g = load_task(c)
    return {"paths": list(p), "y": np.asarray(y), "g": np.asarray(g)}


def exact_mcnemar(correct_variant, correct_orig):
    from scipy.stats import binomtest

    a, o = np.asarray(correct_variant, bool), np.asarray(correct_orig, bool)
    b, c = int((a & ~o).sum()), int((~a & o).sum())
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"b_variant_right_orig_wrong": b, "c_variant_wrong_orig_right": c,
            "test": "exact binomial", "p": p}


# ------------------------------------------------------------ analysis 1 ---

def arm_scores(c, arm, paths):
    task = c["name"] if arm == "original" else f"r5_{c['name']}_{arm}"
    X = evaluate_cv.embeddings(task, paths)
    reps = oof_A_per_repeat(X, c["y"], c["g"], REPEATS)
    return X, reps


def subject_level(c, reps):
    _s, sy, sp = subject_collapse(c["g"], c["y"], np.mean(reps, axis=0))
    return sy, sp


def reference(cohort):
    if cohort in ("spiral", "wave"):
        with open(os.path.join(OUT_DIR, f"ensemble_{cohort}.json"), encoding="utf-8") as fh:
            r = json.load(fh)["baseline_b0"]
        return r, "results_cv/ensemble_%s.json baseline_b0 (round 3)" % cohort
    with open(os.path.join(OUT_DIR, "round4_metrics.json"), encoding="utf-8") as fh:
        r4 = json.load(fh)
    key = {"meander": "reference_meander", "handpd_spiral": "analysis1_spiral",
           "fusion": "analysis2_fusion"}[cohort]
    return r4[key]["A_baseline_b0"], f"results_cv/round4_metrics.json {key} A"


def check_reproduction(cohort, blk):
    ref, src = reference(cohort)
    ok = abs(blk["accuracy"] - ref["accuracy"]) < 1e-9 and abs(blk["auc"] - ref["auc"]) < 1e-9
    log(f"  [{cohort}] original acc {blk['accuracy']:.4f} AUC {blk['auc']:.4f} | "
        f"reference acc {ref['accuracy']:.4f} AUC {ref['auc']:.4f} -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit(f"ABORT: {cohort} original arm does not reproduce {src}")
    return {"reference": src, "reproduced": True}


def score_arms(name, sy, sp_by_arm):
    out, preds = {}, {}
    for arm, sp in sp_by_arm.items():
        preds[arm] = (sp >= 0.5).astype(int)
        out[arm] = block(sy, sp, preds[arm], N_BOOT)
    for arm in VARIANTS:
        out[arm]["mcnemar_vs_original"] = exact_mcnemar(preds[arm] == sy,
                                                        preds["original"] == sy)
    return out


def analysis1(cohorts):
    res, reps_all, feats = {}, {}, {}
    for name in IMAGE_COHORTS:
        c = cohorts[name]
        sp_by_arm, reps_all[name] = {}, {}
        for arm in ARMS:
            paths = c["paths"] if arm == "original" else c["variants"][arm]
            X, reps = arm_scores(c, arm, paths)
            reps_all[name][arm] = reps
            if arm == "original":
                feats[name] = X
            sy, sp_by_arm[arm] = subject_level(c, reps)
        res[name] = score_arms(name, sy, sp_by_arm)
        res[name]["original"]["reproduction"] = check_reproduction(name, res[name]["original"])
    m, s = cohorts["meander"], cohorts["handpd_spiral"]
    sp_by_arm = {}
    for arm in ARMS:
        _subs, sy, sp_by_arm[arm] = fused_A(reps_all["meander"][arm],
                                            reps_all["handpd_spiral"][arm], m, s)
    res["fusion"] = score_arms("fusion", sy, sp_by_arm)
    res["fusion"]["original"]["reproduction"] = check_reproduction("fusion", res["fusion"]["original"])
    return res, feats


# ----------------------------------------------------------- analyses 2/3 ---

def example_picks():
    """The 6 figS3 examples (one HC, one PD per task) from round 3's Grad-CAM cache."""
    z = np.load(os.path.join(OUT_DIR, "gradcam_cache.npz"), allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    picks = []
    for task in ("meander", "spiral", "wave"):
        for truth in ("Healthy", "PD"):
            k = next((q for q, m in enumerate(meta) if m["task"] == task and m["truth"] == truth
                      and m["base_prob_true_class"] >= 0.5), None)
            if k is None:
                k = next(q for q, m in enumerate(meta) if m["task"] == task and m["truth"] == truth)
            picks.append({"task": task, "truth": truth, "file": meta[k]["file"]})
    return picks


def attribution(cohorts, feats, picks):
    os.makedirs(PARTIAL, exist_ok=True)
    summ, kept_all = {}, {}
    for name in IMAGE_COHORTS:
        c = cohorts[name]
        keep = [i for i, p in enumerate(c["paths"]) for e in picks
                if e["task"] == name and os.path.basename(p) == e["file"]]
        part = os.path.join(PARTIAL, f"{name}.json")
        maps_npz = os.path.join(PARTIAL, f"{name}_maps.npz")
        if os.path.exists(part):
            with open(part, encoding="utf-8") as fh:
                rows = json.load(fh)
            kept = dict(np.load(maps_npz, allow_pickle=True)["kept"].item()) if keep else {}
            log(f"  {name}: attribution loaded from {part}")
        else:
            t0 = time.time()
            rows, kept = ra.attribute_cohort(name, c["paths"], c["y"], c["g"], feats[name],
                                             keep_maps=set(keep), log=log)
            with open(part, "w", encoding="utf-8") as fh:
                json.dump(rows, fh)
            np.savez_compressed(maps_npz, kept=np.array(kept, dtype=object))
            log(f"  {name}: {len(rows)} images in {(time.time() - t0) / 60:.1f} min")
        summ[name] = ra.summarise_cohort(rows)
        kept_all[name] = {int(i): v for i, v in kept.items()}
    return summ, kept_all


def device_info():
    import platform

    import scipy
    import sklearn
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    return {"keras_device": "GPU" if gpus else "CPU",
            "torch_work": "none (model A is Keras-only, so no torch was used)",
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                         "numpy": np.__version__, "scipy": scipy.__version__,
                         "tensorflow": tf.__version__}}


def main():
    for f in (SUMMARY, METRICS):
        assert not os.path.exists(f), f"{f} exists; refusing to overwrite"
    np.random.seed(SEED)
    t0 = time.time()
    res = {"plan": "CLAUDE_CODE_PROMPT_ROUND5.md", "devices": device_info()}
    assert res["devices"]["versions"]["sklearn"] == "1.8.0", "round-4 protocol needs sklearn 1.8.0"

    cohorts, qc = {}, {}
    for name in IMAGE_COHORTS:
        c = load_cohort(name)
        c["name"] = name
        c["variants"], qc[name] = build_variants(name, c["paths"], VARIANT_ROOT)
        cohorts[name] = c
        n_bad = sum(r["empty"] or r["over_60pct"] for r in qc[name])
        log(f"  {name}: {len(c['paths'])} images, mask empty/over-60%: {n_bad}")
    res["mask_qc"] = {k: {"n_images": len(v),
                          "n_empty": sum(r["empty"] for r in v),
                          "n_over_60pct": sum(r["over_60pct"] for r in v),
                          "flagged": [r for r in v if r["empty"] or r["over_60pct"]],
                          "mean_coverage": float(np.mean([r["coverage"] for r in v]))}
                      for k, v in qc.items()}

    log("ANALYSIS 1")
    res["analysis1"], feats = analysis1(cohorts)
    os.makedirs(PARTIAL, exist_ok=True)
    with open(os.path.join(PARTIAL, "analysis1.json"), "w", encoding="utf-8") as fh:
        json.dump(res["analysis1"], fh, indent=2, default=float)

    log("ANALYSES 2 and 3")
    picks = example_picks()
    res["example_picks"] = picks
    res["attribution"], kept = attribution(cohorts, feats, picks)
    res["runtime_min"] = round((time.time() - t0) / 60, 1)

    with open(METRICS, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)
    import round5_report
    text = round5_report.render(res)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text)
    log(text)
    import r5_figures
    r5_figures.make_all(res, cohorts, kept)
    log(f"written {SUMMARY}, {METRICS} and figures ({res['runtime_min']} min)")


if __name__ == "__main__":
    main()
