"""
H4: attribution on the STROKES-ONLY model A, four image cohorts. Reuses round-5 machinery
(r5_attribution: held-out repeat-0 heads, linear head, Grad-CAM layers, localisation statistic,
participant-clustered bootstrap) with these round-6 settings:
  methods   Grad-CAM 14x14 (block5e_add) and 28x28 (block3b_add); no Integrated Gradients
  ink mask  Otsu-dark of the 224 strokes-only input, dilated 2 px (patient_ink zham rule)
  deletion  5/10/20/40 % most-attributed pixels vs 10 random draws (seed 1000 + index),
            erased to the median of the non-ink pixels; area between curves as round 5.
Each cohort runs in its own process (memory) and checkpoints every 25 images:
  _round6_partial/h4_<cohort>_rows.json, h4_<cohort>_maps.npz, h4_<cohort>.json (summary).
USAGE  python r6_h4_attribution.py            (runs every unfinished cohort, one process each)
       python r6_h4_attribution.py <cohort>   (one cohort)
"""
import os
import subprocess
import sys

import numpy as np

import evaluate_cv
import r5_attribution as ra
from r5_variants import build_variants, otsu_dark, patient_ink
from r6_common import IMAGE_COHORTS, PARTIAL, VARIANT_ROOT_R5, load, log, save
from round5 import example_picks, load_cohort

METHODS = ("b_gradcam_14x14", "c_gradcam_28x28")
FRACTIONS = ra.FRACTIONS
CHECK_EVERY = 25


def deletion(x, maps, w, b, sign, seed):
    n_px = ra.IMG * ra.IMG
    paper = ~otsu_dark(np.clip(x, 0, 255).astype(np.uint8))
    bg = np.median(x[paper] if paper.any() else x.reshape(-1, 3), axis=0)
    counts = [int(round(f * n_px)) for f in FRACTIONS[1:]]
    batch, tags = [], []
    for m in METHODS:
        order = np.argsort(-maps[m].ravel(), kind="stable")
        for f, n in zip(FRACTIONS[1:], counts):
            batch.append(ra._erase(x, order[:n], bg)); tags.append((m, f))
    rng = np.random.default_rng(seed)
    for d in range(ra.N_RANDOM):
        perm = rng.permutation(n_px)
        for f, n in zip(FRACTIONS[1:], counts):
            batch.append(ra._erase(x, perm[:n], bg)); tags.append(("random", f, d))
    p = ra.prob_true(np.stack(batch), w, b, sign)
    p0 = float(ra.prob_true(x[None], w, b, sign)[0])
    curves = {m: [p0] + [float(p[tags.index((m, f))]) for f in FRACTIONS[1:]] for m in METHODS}
    rand = np.array([[p[tags.index(("random", f, d))] for f in FRACTIONS[1:]] for d in range(ra.N_RANDOM)])
    curves["random_mean"] = [p0] + rand.mean(axis=0).tolist()
    abc = {m: float(np.trapezoid(np.array(curves["random_mean"]) - np.array(curves[m]), FRACTIONS)) for m in METHODS}
    return curves, abc


def run_cohort(cohort):
    if load(f"h4_{cohort}") is not None:
        return
    c = load_cohort(cohort)
    var, _qc = build_variants(cohort, c["paths"], VARIANT_ROOT_R5)
    paths = var["strokes_only"]
    X = evaluate_cv.embeddings(f"r5_{cohort}_strokes_only", paths)
    heads, fold_of = ra.heldout_heads(X, c["y"], c["g"])
    lin = [ra.linear_head(h) for h in heads]
    keep = {i for i, p in enumerate(c["paths"]) for e in example_picks()
            if e["task"] == cohort and os.path.basename(p) == e["file"]}
    state = load(f"h4_{cohort}_rows") or {"rows": []}
    maps_file = os.path.join(PARTIAL, f"h4_{cohort}_maps.npz")
    kept = dict(np.load(maps_file, allow_pickle=True)["kept"].item()) if os.path.exists(maps_file) else {}
    for i in range(len(state["rows"]), len(paths)):
        x = evaluate_cv._load_batch([paths[i]])[0]
        w, b = lin[fold_of[i]]
        sign = 1.0 if c["y"][i] == 1 else -1.0
        maps, logit = ra.gradcam_maps(x, w, b, sign)
        p_ref = heads[fold_of[i]].predict_proba(X[i:i + 1])[0, 1]
        assert abs(1 / (1 + np.exp(-logit)) - p_ref) < 1e-3, f"{cohort} image {i}: TF logit != model A"
        mask = patient_ink(np.clip(x, 0, 255).astype(np.uint8), "spiral")
        curves, abc = deletion(x, maps, w, b, sign, seed=1000 + i)
        state["rows"].append({"i": i, "subject": str(c["g"][i]), "y": int(c["y"][i]),
                              "p_true": float(1 / (1 + np.exp(-sign * logit))), "coverage": float(mask.mean()),
                              "on_ink": {m: ra.on_ink(maps[m], mask) for m in METHODS},
                              "deletion_curves": curves, "abc": abc})
        if i in keep:
            kept[i] = {"strokes": x.astype(np.uint8), "mask": mask, "original_path": c["paths"][i],
                       "y": int(c["y"][i]), **{m: maps[m] for m in METHODS}}
        if (i + 1) % CHECK_EVERY == 0 or i + 1 == len(paths):
            save(f"h4_{cohort}_rows", state)
            np.savez_compressed(maps_file, kept=np.array(kept, dtype=object))
            log(f"    {cohort}: {i + 1}/{len(paths)} attributed")
    save(f"h4_{cohort}", summarise(state["rows"]))


def summarise(rows):
    from scipy.stats import wilcoxon

    subj = np.array([r["subject"] for r in rows])
    cov = np.array([r["coverage"] for r in rows])
    out = {"n_images": len(rows), "n_subjects": int(len(set(subj))), "mean_coverage": float(cov.mean()),
           "localisation": {}, "deletion": {}}
    for m in METHODS:
        oi = np.array([r["on_ink"][m] for r in rows])
        ok = ~np.isnan(oi)
        d = oi[ok] - cov[ok]
        lo, hi = ra.cluster_ci(d, subj[ok])
        out["localisation"][m] = {"n": int(ok.sum()), "mean_on_ink": float(oi[ok].mean()),
                                  "mean_diff": float(d.mean()), "ci": [lo, hi],
                                  "wilcoxon_p": float(wilcoxon(d).pvalue), "frac_above": float((d > 0).mean())}
        a = np.array([r["abc"][m] for r in rows])
        lo, hi = ra.cluster_ci(a, subj)
        out["deletion"][m] = {"mean_abc": float(a.mean()), "ci": [lo, hi],
                              "mean_curve": np.array([r["deletion_curves"][m] for r in rows]).mean(0).tolist(),
                              "mean_random_curve": np.array([r["deletion_curves"]["random_mean"] for r in rows]).mean(0).tolist()}
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_cohort(sys.argv[1])
    else:
        for name in IMAGE_COHORTS:
            if load(f"h4_{name}") is None:
                r = subprocess.run([sys.executable, "-u", __file__, name])
                if r.returncode != 0:
                    sys.exit(f"H4 {name} failed (exit {r.returncode}); rerun to resume from the checkpoint")
        log("H4 done")
