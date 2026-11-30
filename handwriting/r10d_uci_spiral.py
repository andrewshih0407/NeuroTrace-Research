"""
NeuroTrace Round 10d: pre-registered EXTERNAL test of the frozen Zham spiral model on the UCI tablet spirals.
Rules written 2026-11-30 BEFORE any model output on UCI data. Allowed beforehand (and done): file names, counts,
column format, coordinate ranges, and a check that no UCI drawing is in any training folder (0 MD5 matches; closest
perceptual hash 67/256 bits). Nothing below changes after a result; every number is reported. Outputs are new files
(results_cv/round10d_uci_*); nothing earlier is overwritten. This file is hash-locked in
results_cv/round10d_rules_hash.txt before the first run.

DATA. UCI ML Repository dataset 395, "Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet"
(Isenkul, Sakar, Kursun 2014; doi:10.24432/C5Q01S). Columns X;Y;Z;Pressure;GripAngle;Timestamp;TestID. Test 0 =
static spiral (trace the shown spiral), 1 = dynamic spiral (spiral blinks), 2 = circles. Never used before in
NeuroTrace (checked 2026-11-30). One file = one person.
  PRIMARY cohort:   hw_dataset/control (15 HC) vs hw_dataset/parkinson (25 PD), static spiral (test 0).
  SECONDARY:        same persons, dynamic spiral (test 1); and all PD (hw_dataset + new_dataset, 62) vs 15 HC on
                    static spiral. new_dataset has no controls, so it only enlarges the PD side.
  A person without test-0 (or test-1) samples is dropped from that analysis and listed.

RENDERING (fixed now). The model was trained on 256 x 256 scans of pen-on-paper spirals; UCI gives pen samples.
  1. Keep samples with Pressure > 0 (pen on the tablet). Consecutive kept samples are joined by a line; a sample
     with Pressure == 0 breaks the line.
  2. Image coordinates: x right, y down, exactly as recorded (no flip). The ink bounding box is scaled uniformly so
     its longer side is 0.8 x 256 px and centred on a white 256 x 256 canvas.
  3. Black anti-aliased lines (cv2.LINE_AA), integer thickness T. T is chosen ONCE, label-free: T in 1..8
     minimising |median Round 5 ink-mask coverage of the rendered UCI static spirals (all persons, labels unused)
     - median Round 5 ink-mask coverage of the Zham spiral training images|. The same T is used for every analysis.
  4. The rendered image then goes through the identical Round 5 'strokes_only' step as Zham (Otsu dark ink,
     dilate 2 px, white canvas, ink black) and the identical feature extractors.

FROZEN MODEL (nothing fitted on UCI). The Round 7 Zham spiral pipeline trained on ALL Zham spiral persons:
  candidates effnetv2b0 / effnetv2s / convnext_t heads (StandardScaler + balanced LogisticRegression C=1) and their
  mean log-odds; the candidate is chosen by person balanced accuracy in GroupKFold(3) over all Zham spiral persons
  (the Round 7 inner rule); the chosen candidate is refit on all Zham spiral images. Person score = predicted
  probability of the person's single rendered spiral. Threshold 0.5, never tuned on UCI.
  Reference: the same pipeline inside Zham CV gave spiral AUC 0.836 [0.662, 0.961] (Round 7, 28 persons).

REPORTED. AUC with 2000-draw person bootstrap CI (rng 2026), one-sided Mann-Whitney p (PD scored higher), accuracy
with Clopper-Pearson CI, sensitivity, specificity, balanced accuracy, mean score per group, the selected candidate.

VERDICT (primary only; printed exactly once):
  "transfers"         AUC CI lower bound > 0.5
  "does not transfer" otherwise.
Known limits, stated now: only 15 controls (wide CI); different country, device and drawing medium (tablet vs paper),
so a failure cannot separate "model does not generalise" from "rendered tablet ink looks unlike scanned ink".
USAGE  python r10d_uci_spiral.py
"""
import glob
import json
import os

import cv2
import numpy as np
from PIL import Image
from scipy.stats import mannwhitneyu
from sklearn.model_selection import GroupKFold

from common.metrics import bootstrap_auc_ci, clopper_pearson_ci
from r5_variants import patient_ink, strokes_only
from r7h_common import CANDIDATES
from r7h_run import candidate_features, candidate_probs, subject_bal_acc
from r8h_run import strokes_paths
from round5 import load_cohort

UCI = os.path.join("data", "uci_spiral_tablet", "raw")
RENDER = os.path.join("data", "round10d_uci_rendered")
OUT = "results_cv"
SUMMARY = os.path.join(OUT, "round10d_uci_summary.txt")
METRICS = os.path.join(OUT, "round10d_uci_metrics.json")
SIZE, FILL = 256, 0.8
THICKNESSES = range(1, 9)
BOOT_SEED, N_BOOT = 2026, 2000


def person_files():
    hc = sorted(glob.glob(os.path.join(UCI, "hw_dataset", "control", "*.txt")))
    pd1 = sorted(glob.glob(os.path.join(UCI, "hw_dataset", "parkinson", "*.txt")))
    pd2 = sorted(glob.glob(os.path.join(UCI, "new_dataset", "parkinson", "*.txt")))
    return hc, pd1, pd2


def render(path, test_id, thickness):
    d = np.loadtxt(path, delimiter=";", ndmin=2)
    d = d[d[:, 6].astype(int) == test_id]
    if len(d) == 0:
        return None
    on = d[:, 3] > 0
    if not on.any():
        return None
    pts = d[on, :2]
    lo, hi = pts.min(0), pts.max(0)
    scale = FILL * SIZE / max(float((hi - lo).max()), 1.0)
    pix = (d[:, :2] - (lo + hi) / 2) * scale + SIZE / 2
    img = np.full((SIZE, SIZE, 3), 255, np.uint8)
    seg = []
    for k in range(len(d)):
        if on[k]:
            seg.append(pix[k])
        if (not on[k] or k == len(d) - 1) and len(seg) >= 2:
            cv2.polylines(img, [np.round(np.array(seg)).astype(np.int32)], False, (0, 0, 0), thickness, cv2.LINE_AA)
        if not on[k]:
            seg = []
    return img


def coverage(rgb):
    return float(patient_ink(rgb, "spiral").mean())


def choose_thickness(files):
    zham = [coverage(np.asarray(Image.open(p).convert("RGB"))) for p in load_cohort("spiral")["paths"]]
    target = float(np.median(zham))
    rows = []
    for t in THICKNESSES:
        covs = [coverage(im) for im in (render(f, 0, t) for f in files) if im is not None]
        rows.append((abs(float(np.median(covs)) - target), t, float(np.median(covs))))
    best = min(rows)
    return best[1], target, {t: c for _, t, c in rows}


def save_strokes(files, test_id, t, tag):
    """Render, apply the Round 5 strokes_only step, save PNGs; return (paths, kept files, dropped files)."""
    d = os.path.join(RENDER, f"{tag}_T{t}")
    os.makedirs(d, exist_ok=True)
    paths, kept, dropped = [], [], []
    for f in files:
        img = render(f, test_id, t)
        if img is None:
            dropped.append(os.path.basename(f))
            continue
        q = os.path.join(d, os.path.splitext(os.path.basename(f))[0] + ".png")
        if not os.path.exists(q):
            Image.fromarray(strokes_only(img, patient_ink(img, "spiral"))).save(q)
        paths.append(q)
        kept.append(f)
    return paths, kept, dropped


def frozen_model():
    z = load_cohort("spiral")
    y, g = z["y"], z["g"]
    feats = candidate_features("spiral", strokes_paths("spiral"), "strokes_r5")
    idx = np.arange(len(y))
    inner = {c: np.zeros(len(y)) for c in CANDIDATES}
    for a, b in GroupKFold(n_splits=3).split(idx, y, g):
        for c, q in candidate_probs(feats, y, a, b).items():
            inner[c][b] = q
    scores = {c: subject_bal_acc(g, y, inner[c]) for c in CANDIDATES}
    sel = CANDIDATES[int(np.argmax([scores[c] for c in CANDIDATES]))]
    return feats, y, sel, scores


def external_feats(tag, paths):
    from common import backbones as bb
    import evaluate_cv
    return {"effnetv2b0": evaluate_cv.embeddings(f"r10d_{tag}_strokes", paths),
            "effnetv2s": bb.extract(f"r10d_{tag}_strokes", paths, "effnetv2s", "raw", views=("id",))[0],
            "convnext_t": bb.extract(f"r10d_{tag}_strokes", paths, "convnext_t", "raw", views=("id",))[0]}


def predict(zfeats, zy, sel, xfeats):
    """Fit on Zham rows only, predict UCI rows (their placeholder labels are never used for fitting)."""
    allf = {b: np.vstack([zfeats[b], xfeats[b]]) for b in CANDIDATES[:3]}
    n, m = len(zy), len(xfeats["effnetv2b0"])
    yy = np.concatenate([zy, np.zeros(m, int)])
    return candidate_probs(allf, yy, np.arange(n), np.arange(n, n + m))[sel]


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    auc, lo, hi = bootstrap_auc_ci(y, p, n_boot=N_BOOT, seed=BOOT_SEED)
    pred = (p >= 0.5).astype(int)
    k, n = int((pred == y).sum()), len(y)
    sens = float(pred[y == 1].mean())
    spec = float(1 - pred[y == 0].mean())
    return {"n_pd": int(y.sum()), "n_hc": int((y == 0).sum()), "auc": float(auc), "auc_ci": [lo, hi],
            "mw_p_one_sided": float(mannwhitneyu(p[y == 1], p[y == 0], alternative="greater").pvalue),
            "acc": k / n, "acc_ci": list(clopper_pearson_ci(k, n)), "correct": k, "sens": sens, "spec": spec,
            "bal_acc": (sens + spec) / 2, "mean_score_pd": float(p[y == 1].mean()),
            "mean_score_hc": float(p[y == 0].mean())}


def line(name, m):
    return (f"  {name:24s} AUC {m['auc']:.3f} [{m['auc_ci'][0]:.3f}, {m['auc_ci'][1]:.3f}], one-sided p "
            f"{m['mw_p_one_sided']:.4f}; acc {m['acc']:.3f} [{m['acc_ci'][0]:.3f}, {m['acc_ci'][1]:.3f}] "
            f"({m['correct']}/{m['n_pd'] + m['n_hc']}), sens {m['sens']:.3f}, spec {m['spec']:.3f}, bal acc "
            f"{m['bal_acc']:.3f}; mean score PD {m['mean_score_pd']:.3f} / HC {m['mean_score_hc']:.3f} "
            f"(n {m['n_pd']} PD / {m['n_hc']} HC)")


def main():
    for f in (SUMMARY, METRICS):
        if os.path.exists(f):
            raise SystemExit(f"refusing to overwrite {f}")
    hc, pd1, pd2 = person_files()
    t, target, covs = choose_thickness(hc + pd1 + pd2)
    zfeats, zy, sel, inner_scores = frozen_model()
    analyses = {"primary_static_hw": (hc + pd1, 0), "secondary_dynamic_hw": (hc + pd1, 1),
                "secondary_static_allpd": (hc + pd1 + pd2, 0)}
    out = {"thickness": t, "zham_median_coverage": target, "uci_median_coverage_by_T": covs,
           "selected_candidate": sel, "inner_bal_acc": inner_scores, "analyses": {}}
    lines = ["NeuroTrace Round 10d: frozen Zham spiral model on UCI tablet spirals (rules in r10d_uci_spiral.py)",
             f"Rendering thickness T = {t} (Zham median ink coverage {target:.4f}; UCI median at T: "
             + ", ".join(f"{k}: {v:.4f}" for k, v in covs.items()) + ")",
             f"Frozen model candidate selected on all Zham spiral persons: {sel} (inner person bal acc "
             + ", ".join(f"{k} {v:.3f}" for k, v in inner_scores.items()) + ")",
             "Reference: Zham spiral inside its own CV, AUC 0.836 [0.662, 0.961] (Round 7, 28 persons)", ""]
    for name, (files, test_id) in analyses.items():
        tag = "static" if test_id == 0 else "dynamic"
        paths, kept, dropped = save_strokes(files, test_id, t, tag)
        y = np.array([0 if f"{os.sep}control{os.sep}" in f else 1 for f in kept])
        p = predict(zfeats, zy, sel, external_feats(name, paths))
        m = metrics(y, p)
        m["dropped_persons"] = dropped
        m["scores"] = {os.path.basename(f): float(s) for f, s in zip(kept, p)}
        out["analyses"][name] = m
        lines.append(line(name, m) + (f"; dropped {dropped}" if dropped else ""))
    verdict = "transfers" if out["analyses"]["primary_static_hw"]["auc_ci"][0] > 0.5 else "does not transfer"
    out["verdict"] = verdict
    lines += ["", f"VERDICT (primary): {verdict}"]
    with open(METRICS, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
