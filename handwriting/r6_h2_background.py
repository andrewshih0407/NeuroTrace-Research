"""
H2: background-only test. Pixels farther than 20 px from any dark pixel (Otsu-dark OR HandPD
blue pen, dilated 20 px) are kept; everything else is set to the image's per-channel median.
Model A, round-4 folds. Pre-stated: AUC >= 0.75 "acquisition confound confirmed";
< 0.65 "no evidence of a background confound"; otherwise "inconclusive".
Also a per-class table: mean far-background RGB, width/height, DPI metadata, file format.
Checkpoints: _round6_partial/h2_<cohort>.json (+ reps npz), h2_fusion.json.
"""
import os
from collections import Counter

import cv2
import numpy as np
from PIL import Image

import evaluate_cv
from r5_variants import BLUE_MINUS_RED, HANDPD_COHORTS, load_rgb_like_model, otsu_dark
from r6_common import (BG_CONFIRMED, BG_DILATE_PX, BG_NONE, IMAGE_COHORTS, N_BOOT, REPEATS,
                       VARIANT_ROOT_R6, load, load_reps, log, save, save_reps)
from round4 import block, fused_A, oof_A_per_repeat
from round5 import exact_mcnemar, load_cohort, subject_level


def verdict(auc):
    if auc >= BG_CONFIRMED:
        return "acquisition confound confirmed"
    if auc < BG_NONE:
        return "no evidence of a background confound"
    return "inconclusive"


def background_only(rgb, cohort):
    dark = otsu_dark(rgb)
    if cohort in HANDPD_COHORTS:
        a = rgb.astype(np.int16)
        dark |= (a[:, :, 2] - a[:, :, 0]) > BLUE_MINUS_RED
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BG_DILATE_PX + 1, 2 * BG_DILATE_PX + 1))
    near = cv2.dilate(dark.astype(np.uint8), k, iterations=1) > 0
    far = ~near
    med = np.median(rgb.reshape(-1, 3), axis=0).astype(np.uint8)
    out = np.empty_like(rgb)
    out[:] = med
    out[far] = rgb[far]
    return out, far


def build(cohort, paths):
    d = os.path.join(VARIANT_ROOT_R6, cohort, "background_only")
    os.makedirs(d, exist_ok=True)
    out, meta = [], []
    for i, p in enumerate(paths):
        rgb = load_rgb_like_model(p)
        img, far = background_only(rgb, cohort)
        q = os.path.join(d, f"{i:04d}_{os.path.splitext(os.path.basename(p))[0]}.png")
        if not os.path.exists(q):
            Image.fromarray(img).save(q)
        out.append(q)
        with Image.open(p) as im:
            info = {"width": im.width, "height": im.height, "format": im.format,
                    "dpi": str(tuple(round(float(v), 1) for v in im.info["dpi"])) if "dpi" in im.info else "none"}
        bg = rgb[far].mean(axis=0) if far.any() else np.full(3, np.nan)
        meta.append({**info, "far_fraction": float(far.mean()), "bg_rgb": bg.tolist()})
    return out, meta


def per_class_table(y, meta):
    rows = {}
    for lab, name in ((0, "healthy"), (1, "pd")):
        m = [x for x, yy in zip(meta, y) if yy == lab]
        rgb = np.nanmean(np.array([x["bg_rgb"] for x in m]), axis=0)
        rows[name] = {"n_images": len(m), "mean_background_rgb": [round(float(v), 1) for v in rgb],
                      "mean_far_background_fraction": float(np.mean([x["far_fraction"] for x in m])),
                      "n_no_far_background": sum(x["far_fraction"] == 0 for x in m),
                      "width_height": dict(Counter(f"{x['width']}x{x['height']}" for x in m).most_common(5)),
                      "n_distinct_sizes": len({(x["width"], x["height"]) for x in m}),
                      "dpi": dict(Counter(x["dpi"] for x in m)), "format": dict(Counter(x["format"] for x in m))}
    return rows


def run_cohort(cohort):
    if (done := load(f"h2_{cohort}")) is not None:
        return done
    c = load_cohort(cohort)
    paths, meta = build(cohort, c["paths"])
    X = evaluate_cv.embeddings(f"r6_bg_{cohort}", paths)
    reps = oof_A_per_repeat(X, c["y"], c["g"], REPEATS)
    save_reps(f"h2_{cohort}", reps)
    sy, sp = subject_level(c, reps)
    pred = (sp >= 0.5).astype(int)
    res = {"background_only": block(sy, sp, pred, N_BOOT), "table": per_class_table(c["y"], meta),
           "example_paths": {"original": [c["paths"][int(np.argmax(c["y"] == k))] for k in (0, 1)],
                             "background_only": [paths[int(np.argmax(c["y"] == k))] for k in (0, 1)]}}
    sy0, sp0 = subject_level(c, load_reps(f"h3_{cohort}_original"))
    res["background_only"]["mcnemar_vs_original"] = exact_mcnemar(pred == sy, (sp0 >= 0.5).astype(int) == sy0)
    res["verdict"] = verdict(res["background_only"]["auc"])
    save(f"h2_{cohort}", res)
    log(f"  H2 {cohort}: background-only AUC {res['background_only']['auc']:.3f} -> {res['verdict']}")
    return res


def run_fusion():
    if (done := load("h2_fusion")) is not None:
        return done
    m, s = load_cohort("meander"), load_cohort("handpd_spiral")
    _subs, sy, sp = fused_A(load_reps("h2_meander"), load_reps("h2_handpd_spiral"), m, s)
    _subs, sy0, sp0 = fused_A(load_reps("h3_meander_original"), load_reps("h3_handpd_spiral_original"), m, s)
    pred = (sp >= 0.5).astype(int)
    res = {"background_only": block(sy, sp, pred, N_BOOT)}
    res["background_only"]["mcnemar_vs_original"] = exact_mcnemar(pred == sy, (sp0 >= 0.5).astype(int) == sy0)
    res["verdict"] = verdict(res["background_only"]["auc"])
    save("h2_fusion", res)
    log(f"  H2 fusion: background-only AUC {res['background_only']['auc']:.3f} -> {res['verdict']}")
    return res


if __name__ == "__main__":
    for name in IMAGE_COHORTS:
        run_cohort(name)
    run_fusion()
