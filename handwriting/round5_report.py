"""Formats results_cv/round5_metrics.json into round5_summary.txt.

All interpretive text and every rule below was written BEFORE round 5 ran.
Tables and verdicts are filled in mechanically from the metrics.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COHORTS = ("meander", "handpd_spiral", "fusion", "spiral", "wave")
NICE = {"meander": "HandPD meander", "handpd_spiral": "HandPD spiral",
        "fusion": "HandPD meander+spiral fusion", "spiral": "Zham spiral",
        "wave": "Zham wave"}
ARMS = ("original", "strokes_only", "strokes_erased", "size_normalized")
METHODS = {"a_gradcam_7x7": "(a) Grad-CAM 7x7 (top_activation)",
           "b_gradcam_14x14": "(b) Grad-CAM 14x14 (block5e_add)",
           "c_gradcam_28x28": "(c) Grad-CAM 28x28 (block3b_add)",
           "d_ig": "(d) Integrated Gradients, 50 steps, white baseline"}

PROVENANCE = """PROVENANCE -- READ THIS FIRST
  The plan (CLAUDE_CODE_PROMPT_ROUND5.md) was fixed before any round-5
  analysis was run: model, protocol, masks, variants, layers, metrics and
  interpretation rules. Nothing was changed after results were seen, and
  every number the plan produces is reported below, including nulls.

  Points the plan left open, settled from the plan text and the model's
  structure alone, before running (none chosen by looking at an outcome):
    - HandPD patient ink = pixels with blue - red > 30 (the literal rule; no
      extra darkness test), dilated 2 px with a 5x5 ellipse. Zham ink =
      Otsu-dark pixels, dilated 2 px. Masks are made at the resolution of use
      (native for the variants, 224 px for attribution).
    - Variants are written as PNG and read back through model A's own loader
      (keras load_img, 224 px), so they differ from the original ONLY in the
      edit. Size-normalised images are padded with white and resized with
      INTER_AREA. An empty mask yields a blank white strokes-only image.
    - 'Reproduce round 4 exactly' is checked on subject-level accuracy and AUC.
      Zham spiral/wave were not in round 4, so their original arm is checked
      against round 3 (results_cv/ensemble_*.json baseline_b0) instead.
    - Fusion is a cohort for analysis 1 only (it has no images of its own);
      analyses 2 and 3 cover the four image cohorts.
    - 'Block with 14x14 / 28x28 output' = the LAST block output at that
      resolution: block5e_add and block3b_add. The 7x7 map is top_activation.
    - Round 3's Grad-CAM averaged five CNN backbones on a different image
      loader. Method (a) is the same procedure for model A alone (B0, model
      A's loader), so it reproduces round 3's METHOD, not its number. Round
      3's result is restated unchanged at the end.
    - All four maps are min-max normalised before the statistic, as round 3
      did. Deletion fills pixels with the image's median paper colour (pixels
      outside the Otsu-dark mask); random draws are nested across fractions;
      the deletion curve includes fraction 0.
    - McNemar is exact binomial throughout. Accuracy, sensitivity and
      specificity CIs are Clopper-Pearson; AUC CIs are a 2000-draw participant
      bootstrap.

  PRE-STATED INTERPRETATION (analysis 1, per cohort; every rule that fires is
  reported; if none fires the verdict is 'mixed'):
    R1 strokes-only AUC within 0.05 of original AND strokes-erased AUC < 0.65
       -> the model relies on the drawn strokes
    R2 strokes-erased AUC >= 0.80
       -> substantial information outside the strokes (paper, scan, template)
    R3 size-normalised AUC more than 0.10 below strokes-only
       -> drawing size contributes materially
  Localisation (analysis 2) uses round 3's rules: CI above zero -> attribution
  concentrates on the patient's strokes; CI spans zero -> not demonstrated;
  CI below zero -> attribution avoids the strokes.
  Deletion (analysis 3): CI of the area between curves above zero -> the map
  is faithful (its pixels matter more than random ones); spans zero -> not
  demonstrated; below zero -> less faithful than random."""


def pct(x):
    return "  n/a " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:5.1f}%"


def ci(c, scale=100.0, fmt="{:.1f}"):
    if c is None or any(isinstance(v, float) and math.isnan(v) for v in c):
        return "(n/a)"
    return "(" + fmt.format(c[0] * scale) + "-" + fmt.format(c[1] * scale) + ")"


def verdicts(a1):
    o, so, se, sn = (a1[k]["auc"] for k in ARMS)
    fired = []
    if abs(so - o) <= 0.05 and se < 0.65:
        fired.append("R1: the model relies on the drawn strokes")
    if se >= 0.80:
        fired.append("R2: substantial information outside the strokes (paper, scan, template)")
    if so - sn > 0.10:
        fired.append("R3: drawing size contributes materially")
    return fired or ["mixed (no pre-stated rule fires)"]


def a1_table(name, a1):
    o = a1["original"]
    L = [f"[{NICE[name]}]  n={o['n']} subjects ({o['n_healthy']} healthy / {o['n_pd']} PD), "
         f"majority floor {pct(o['majority_floor']).strip()}",
         f"  original reproduces {o['reproduction']['reference']}: {o['reproduction']['reproduced']}",
         "",
         f"  {'variant':<16s}{'accuracy (95% CI)':<24s}{'sens':>7s}{'spec':>7s}"
         f"   {'AUC (95% CI)':<22s}{'dAUC':>7s}   McNemar vs original"]
    for arm in ARMS:
        b = a1[arm]
        lo, hi = b["auc_ci"]
        auc = f"{b['auc']:.3f} ({lo:.3f}-{hi:.3f})"
        mc = b.get("mcnemar_vs_original")
        tail = (f"b={mc['b_variant_right_orig_wrong']} c={mc['c_variant_wrong_orig_right']} "
                f"p={mc['p']:.3f}" if mc else "--")
        L.append(f"  {arm:<16s}{pct(b['accuracy']) + ' ' + ci(b['accuracy_ci']):<24s}"
                 f"{pct(b['sensitivity']):>7s}{pct(b['specificity']):>7s}   {auc:<22s}"
                 f"{b['auc'] - o['auc']:+7.3f}   {tail}")
    L += ["", "  verdict: " + "; ".join(verdicts(a1)), ""]
    return L


def loc_verdict(lo, hi):
    if lo > 0:
        return "concentrates on strokes"
    if hi < 0:
        return "AVOIDS strokes"
    return "not demonstrated"


def a2_lines(attr):
    L = []
    for c in ("meander", "handpd_spiral", "spiral", "wave"):
        s = attr[c]
        L += [f"[{NICE[c]}]  {s['n_images']} images / {s['n_subjects']} participants, "
              f"mean patient-ink coverage {s['mean_coverage']:.4f}", ""]
        for m, lab in METHODS.items():
            r = s["localisation"][m]
            L.append(f"  {lab:<52s} on-ink {r['mean_on_ink']:.4f}  diff {r['mean_diff']:+.4f} "
                     f"CI [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]  Wilcoxon p={r['wilcoxon_p']:.3g}  "
                     f"above null {r['frac_above'] * 100:.1f}%  -> {loc_verdict(*r['ci'])}")
        L.append("")
    return L


def a3_lines(attr):
    L = []
    for c in ("meander", "handpd_spiral", "spiral", "wave"):
        s = attr[c]
        L.append(f"[{NICE[c]}]")
        for m in ("b_gradcam_14x14", "d_ig"):
            r = s["deletion"][m]
            cur = " ".join(f"{v:.3f}" for v in r["mean_curve"])
            rnd = " ".join(f"{v:.3f}" for v in r["mean_random_curve"])
            v = ("faithful" if r["ci"][0] > 0 else
                 "less faithful than random" if r["ci"][1] < 0 else "not demonstrated")
            L += [f"  {METHODS[m]}",
                  f"    mean P(true) at 0/5/10/20/40%: attributed {cur} | random {rnd}",
                  f"    area between curves {r['mean_abc']:+.4f} "
                  f"CI [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] -> {v}"]
        L.append("")
    return L


def round3_restated():
    p = os.path.join(HERE, "results_cv", "saliency_localization_full.json")
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)["per_task"]
    L = ["ROUND-3 SALIENCY RESULT, RESTATED UNCHANGED (results_cv/saliency_localization_full.txt)",
         "  5-CNN-ensemble Grad-CAM, Otsu ink mask dilated 4 px, same statistic.", ""]
    for t, b in d.items():
        L.append(f"  {t}: on-ink {b['mean_on_ink']:.3f} vs coverage {b['mean_coverage']:.3f}, "
                 f"difference {b['mean_diff']:+.4f}, 95% CI [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}], "
                 f"Wilcoxon p={b['wilcoxon_p']:.3g}")
    return L + [""]


def qc_lines(qc):
    L = ["PATIENT-INK MASK QC (flagged images are kept, not dropped)"]
    for c, q in qc.items():
        n = q["n_images"]
        L.append(f"  {NICE[c]:<16s} {n} images, mean coverage {q['mean_coverage']:.3f}; "
                 f"empty {q['n_empty']} ({q['n_empty'] / n * 100:.1f}%), "
                 f">60% {q['n_over_60pct']} ({q['n_over_60pct'] / n * 100:.1f}%)")
        for r in q["flagged"]:
            L.append(f"      {r['file']}: coverage {r['coverage']:.3f}"
                     f"{' EMPTY' if r['empty'] else ''}{' >60%' if r['over_60pct'] else ''}")
    return L + [""]


def render(res):
    d = res["devices"]
    L = ["ROUND 5: DOES THE HANDWRITING MODEL USE THE PEN STROKES?", "=" * 78, "",
         PROVENANCE, "",
         "COMPUTE",
         f"  Keras (model A, all analyses) on {d['keras_device']}; torch work: {d['torch_work']}",
         f"  versions: {', '.join(f'{k} {v}' for k, v in d['versions'].items())}", ""]
    L += qc_lines(res["mask_qc"])
    L += ["=" * 78, "ANALYSIS 1 (PRIMARY) -- necessity and sufficiency, model A, "
          "subject-grouped 5-fold x3", "=" * 78, ""]
    for c in COHORTS:
        L += a1_table(c, res["analysis1"][c])
    L += ["=" * 78, "ANALYSIS 2 (SECONDARY) -- attribution localisation on original images",
          "  statistic: on-ink share minus patient-ink coverage, per image; "
          "participant-clustered bootstrap CI (2000); Wilcoxon", "=" * 78, ""]
    L += a2_lines(res["attribution"])
    L += ["=" * 78, "ANALYSIS 3 (SECONDARY) -- deletion curves, methods (b) and (d)", "=" * 78, ""]
    L += a3_lines(res["attribution"])
    L += round3_restated()
    L += [f"runtime {res['runtime_min']} min", ""]
    return "\n".join(L)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as fh:
        print(render(json.load(fh)))
